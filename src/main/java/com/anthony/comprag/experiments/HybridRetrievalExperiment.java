package com.anthony.comprag.experiments;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallzhv15.BgeSmallZhV15EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/**
 * 第 6 周 Day 1：混合检索实验——向量(带闸门) vs BM25(手写) vs RRF 融合。
 * 靶子：v2 沉淀的漏召回探针（放贷实地看看/存5万现金/贷款收不回记账）。
 * 讲义：importTantlearing/weeks/week06-混合检索与pgvector/Day1-讲义-混合检索BM25与RRF.md
 */
public class HybridRetrievalExperiment {

    private static final String CORPUS_DIR = "corpus";
    private static final String FILE_EXTENSION = ".txt";
    private static final String METADATA_FILE_NAME = "file_name";

    private static final int SEGMENT_MAX_CHARS = 300;
    private static final int SEGMENT_OVERLAP_CHARS = 30;
    private static final double MIN_SCORE_GATE = 0.80;
    private static final int TOP_K = 3;
    private static final int HYBRID_CANDIDATES_EACH = 5;
    private static final int RRF_K = 60;
    private static final double BM25_K1 = 1.2;
    private static final double BM25_B = 0.75;

    record Probe(String question, String expectedFilePrefix, List<String> expectedKeywords) {}

    private static final List<Probe> POSITIVE_PROBES = List.of(
            new Probe("放贷之前银行要去实地看看吗", "01", List.of("实地调查", "贷前调查")),
            new Probe("给客户卖理财之前要先给他做测评吗", "02", List.of("风险承受能力", "测评")),
            new Probe("一天存5万现金银行要上报吗", "03", List.of("大额交易", "5万")),
            new Probe("拉存款送东西违规吗", "04", List.of("揽储", "变相")),
            new Probe("欠款人不还钱银行能骚扰他家人吗", "05", List.of("催收", "第三人")),
            new Probe("客户买完保险几天内能无理由退吗", "06", List.of("犹豫期")),
            new Probe("客户投诉了找不到人管怎么办", "07", List.of("首问负责")),
            new Probe("把银行卡借给别人用会怎么样", "08", List.of("出借", "出租")),
            new Probe("贷款收不回来在账上怎么记", "09", List.of("五级分类", "不良"))
    );

    private static final List<String> NEGATIVE_PROBES = List.of(
            "信用卡积分怎么兑换礼品",
            "银行办公楼装修标准是什么",
            "员工差旅报销流程怎么走"
    );

    public static void main(String[] args) {
        EmbeddingModel model = new BgeSmallZhV15EmbeddingModel();
        List<TextSegment> segments = loadSegments();
        System.out.println("切片: " + segments.size() + "（基线300/30）| 正面 " + POSITIVE_PROBES.size()
                + " | 负面 " + NEGATIVE_PROBES.size() + " | 闸门 " + MIN_SCORE_GATE + "\n");

        InMemoryEmbeddingStore<TextSegment> vectorStore = new InMemoryEmbeddingStore<>();
        vectorStore.addAll(model.embedAll(segments).content(), segments);
        Bm25Index bm25 = Bm25Index.build(segments);

        System.out.println("========== 模式1：纯向量（带闸门0.80，v2对照组）==========");
        int[] vectorScore = runVectorMode(model, vectorStore);
        System.out.println("\n========== 模式2：纯BM25（字面检索）==========");
        int[] bm25Score = runBm25Mode(model, bm25, segments);
        System.out.println("\n========== 模式3：混合RRF（向量Top5 + BM25 Top5 → 排名融合）==========");
        int[] hybridScore = runHybridMode(model, vectorStore, bm25, segments);

        System.out.println("\n================ 汇总对比（v2基线=向量5/9）================");
        System.out.printf("%-14s %10s %10s %12s%n", "模式", "文件命中", "段级命中", "负面可拒");
        System.out.printf("%-14s %7d/%d %7d/%d %7d/%d%n", "向量(闸门)",
                vectorScore[0], POSITIVE_PROBES.size(), vectorScore[1], POSITIVE_PROBES.size(),
                vectorScore[2], NEGATIVE_PROBES.size());
        System.out.printf("%-14s %7d/%d %7d/%d %7d/%d%n", "BM25",
                bm25Score[0], POSITIVE_PROBES.size(), bm25Score[1], POSITIVE_PROBES.size(),
                bm25Score[2], NEGATIVE_PROBES.size());
        System.out.printf("%-14s %7d/%d %7d/%d %7d/%d%n", "混合RRF",
                hybridScore[0], POSITIVE_PROBES.size(), hybridScore[1], POSITIVE_PROBES.size(),
                hybridScore[2], NEGATIVE_PROBES.size());
    }

    // ---------- 模式1：向量 + 闸门 ----------
    private static int[] runVectorMode(EmbeddingModel model, InMemoryEmbeddingStore<TextSegment> store) {
        int fileHits = 0;
        int segmentHits = 0;
        for (Probe probe : POSITIVE_PROBES) {
            List<EmbeddingMatch<TextSegment>> matches = vectorSearch(model, store, probe.question(), TOP_K, MIN_SCORE_GATE);
            if (matches.isEmpty()) {
                System.out.printf("  ✗✗ %s → 低于闸门（漏召回）%n", probe.question());
                continue;
            }
            boolean[] hit = judge(matches.get(0).embedded(), probe);
            fileHits += hit[0] ? 1 : 0;
            segmentHits += hit[1] ? 1 : 0;
            printHit("  ", probe, matches.get(0), hit);
        }
        int rejectable = 0;
        for (String negative : NEGATIVE_PROBES) {
            boolean blocked = vectorSearch(model, store, negative, 1, MIN_SCORE_GATE).isEmpty();
            rejectable += blocked ? 1 : 0;
            System.out.printf("  %s [负面] %s%n", blocked ? "✓可拒" : "⚠误放行", negative);
        }
        return new int[]{fileHits, segmentHits, rejectable};
    }

    // ---------- 模式2：纯BM25 ----------
    private static int[] runBm25Mode(EmbeddingModel model, Bm25Index bm25, List<TextSegment> segments) {
        int fileHits = 0;
        int segmentHits = 0;
        for (Probe probe : POSITIVE_PROBES) {
            List<Bm25Index.Scored> top = bm25.search(probe.question(), TOP_K);
            TextSegment top1 = top.get(0).doc();
            double vecScore = cosine(model, probe.question(), top1);
            boolean[] hit = judge(top1, probe);
            fileHits += hit[0] ? 1 : 0;
            segmentHits += hit[1] ? 1 : 0;
            System.out.printf("  %s%s %s → %s (bm25=%.2f 向量=%.4f)%n",
                    hit[0] ? "✓" : "✗", hit[1] ? "✓" : "✗", probe.question(),
                    fileOf(top1), top.get(0).score(), vecScore);
        }
        int rejectable = 0;
        for (String negative : NEGATIVE_PROBES) {
            TextSegment top1 = bm25.search(negative, 1).get(0).doc();
            double vecScore = cosine(model, negative, top1);
            boolean blockable = vecScore < MIN_SCORE_GATE;   // BM25无闸门，只能靠二次向量分拦截
            rejectable += blockable ? 1 : 0;
            System.out.printf("  %s [负面] %s → %s (向量=%.4f)%n",
                    blockable ? "✓二次验证可拒" : "⚠连向量分都拦不住", negative, fileOf(top1), vecScore);
        }
        return new int[]{fileHits, segmentHits, rejectable};
    }

    // ---------- 模式3：混合RRF ----------
    private static int[] runHybridMode(EmbeddingModel model, InMemoryEmbeddingStore<TextSegment> store,
                                       Bm25Index bm25, List<TextSegment> segments) {
        int fileHits = 0;
        int segmentHits = 0;
        for (Probe probe : POSITIVE_PROBES) {
            List<EmbeddingMatch<TextSegment>> vTop = vectorSearch(model, store, probe.question(), HYBRID_CANDIDATES_EACH, 0.0);
            List<Bm25Index.Scored> bTop = bm25.search(probe.question(), HYBRID_CANDIDATES_EACH);
            TextSegment fused = rrfFuse(vTop, bTop, segments);
            double vecScore = cosine(model, probe.question(), fused);
            boolean[] hit = judge(fused, probe);
            fileHits += hit[0] ? 1 : 0;
            segmentHits += hit[1] ? 1 : 0;
            System.out.printf("  %s%s %s → %s (融合top1 向量=%.4f)%n",
                    hit[0] ? "✓" : "✗", hit[1] ? "✓" : "✗", probe.question(), fileOf(fused), vecScore);
        }
        int rejectable = 0;
        for (String negative : NEGATIVE_PROBES) {
            List<EmbeddingMatch<TextSegment>> vTop = vectorSearch(model, store, negative, HYBRID_CANDIDATES_EACH, 0.0);
            List<Bm25Index.Scored> bTop = bm25.search(negative, HYBRID_CANDIDATES_EACH);
            TextSegment fused = rrfFuse(vTop, bTop, segments);
            double vecScore = cosine(model, negative, fused);
            boolean blockable = vecScore < MIN_SCORE_GATE;
            rejectable += blockable ? 1 : 0;
            System.out.printf("  %s [负面] %s → %s (向量=%.4f)%n",
                    blockable ? "✓二次验证可拒" : "⚠误放行风险", negative, fileOf(fused), vecScore);
        }
        return new int[]{fileHits, segmentHits, rejectable};
    }

    /** RRF：score(d) = Σ 1/(k + rank_i(d))，k=60，按片段对象引用对齐 */
    private static TextSegment rrfFuse(List<EmbeddingMatch<TextSegment>> vTop,
                                       List<Bm25Index.Scored> bTop, List<TextSegment> segments) {
        Map<TextSegment, Double> fused = new HashMap<>();
        for (int rank = 1; rank <= vTop.size(); rank++) {
            fused.merge(vTop.get(rank - 1).embedded(), 1.0 / (RRF_K + rank), Double::sum);
        }
        for (int rank = 1; rank <= bTop.size(); rank++) {
            fused.merge(bTop.get(rank - 1).doc(), 1.0 / (RRF_K + rank), Double::sum);
        }
        return fused.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey)
                .orElseThrow();
    }

    // ---------- 手写 BM25（bigram 分词）----------
    static class Bm25Index {
        record Scored(TextSegment doc, double score) {}

        private final List<TextSegment> docs;
        private final List<Map<String, Integer>> termFreqs;
        private final Map<String, Integer> docFreq;
        private final List<Integer> lengths;
        private final double avgLength;

        private Bm25Index(List<TextSegment> docs, List<Map<String, Integer>> termFreqs,
                          Map<String, Integer> docFreq, List<Integer> lengths, double avgLength) {
            this.docs = docs;
            this.termFreqs = termFreqs;
            this.docFreq = docFreq;
            this.lengths = lengths;
            this.avgLength = avgLength;
        }

        static Bm25Index build(List<TextSegment> docs) {
            List<Map<String, Integer>> tfs = new ArrayList<>();
            for (TextSegment doc : docs) {
                List<String> tokens = bigrams(doc.text());
                Map<String, Integer> tf = new HashMap<>();
                for (String t : tokens) {
                    tf.merge(t, 1, Integer::sum);
                }
                tfs.add(tf);
            }
            Map<String, Integer> df = new HashMap<>();
            for (Map<String, Integer> tf : tfs) {
                for (String term : tf.keySet()) {
                    df.merge(term, 1, Integer::sum);
                }
            }
            List<Integer> lengths = tfs.stream().map(m -> m.values().stream().mapToInt(Integer::intValue).sum()).toList();
            double avg = lengths.stream().mapToInt(Integer::intValue).average().orElse(1);
            return new Bm25Index(docs, tfs, df, lengths, avg);
        }

        List<Scored> search(String query, int topK) {
            List<String> queryTerms = bigrams(query);
            List<Scored> all = new ArrayList<>();
            for (int i = 0; i < docs.size(); i++) {
                double score = 0;
                for (String term : queryTerms) {
                    Integer tf = termFreqs.get(i).get(term);
                    if (tf == null) {
                        continue;
                    }
                    double idf = Math.log(1 + (docs.size() - docFreq.get(term) + 0.5) / (docFreq.get(term) + 0.5));
                    double norm = 1 - BM25_B + BM25_B * lengths.get(i) / avgLength;
                    score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * norm);
                }
                if (score > 0) {
                    all.add(new Scored(docs.get(i), score));
                }
            }
            all.sort(Comparator.comparingDouble(Scored::score).reversed());
            return all.subList(0, Math.min(topK, all.size()));
        }

        /** 中文二元分词：只保留字母数字，两两成词 */
        private static List<String> bigrams(String text) {
            StringBuilder clean = new StringBuilder();
            for (char c : text.toCharArray()) {
                if (Character.isLetterOrDigit(c)) {
                    clean.append(c);
                }
            }
            List<String> tokens = new ArrayList<>();
            for (int i = 0; i + 1 < clean.length(); i++) {
                tokens.add(clean.substring(i, i + 2));
            }
            return tokens;
        }
    }

    // ---------- 公共工具 ----------
    private static List<EmbeddingMatch<TextSegment>> vectorSearch(EmbeddingModel model,
                                                                  InMemoryEmbeddingStore<TextSegment> store,
                                                                  String query, int topK, double minScore) {
        Embedding q = model.embed(query).content();
        return store.search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(q).maxResults(topK).minScore(minScore).build())
                .matches();
    }

    private static double cosine(EmbeddingModel model, String query, TextSegment segment) {
        float[] a = model.embed(query).content().vector();
        float[] b = model.embed(segment.text()).content().vector();
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        return dot / (Math.sqrt(na) * Math.sqrt(nb));
    }

    private static boolean[] judge(TextSegment top1, Probe probe) {
        boolean fileHit = fileOf(top1).startsWith(probe.expectedFilePrefix());
        boolean segmentHit = fileHit && probe.expectedKeywords().stream().anyMatch(top1.text()::contains);
        return new boolean[]{fileHit, segmentHit};
    }

    private static void printHit(String indent, Probe probe, EmbeddingMatch<TextSegment> m, boolean[] hit) {
        System.out.printf("%s%s%s %s → %s (%.4f) 段级%s%n", indent,
                hit[0] ? "✓" : "✗", hit[1] ? "✓" : "✗", probe.question(),
                fileOf(m.embedded()), m.score(), hit[1] ? "✓" : "✗");
    }

    private static String fileOf(TextSegment segment) {
        String file = segment.metadata().getString(METADATA_FILE_NAME);
        return file != null ? file : "(未知来源)";
    }

    private static List<TextSegment> loadSegments() {
        Path dir = Path.of(CORPUS_DIR);
        if (!Files.isDirectory(dir)) {
            throw new IllegalStateException("语料目录不存在: " + dir.toAbsolutePath() + "（请在项目根目录运行）");
        }
        List<TextSegment> all = new ArrayList<>();
        try (Stream<Path> paths = Files.list(dir)) {
            List<Path> files = new ArrayList<>(paths
                    .filter(p -> p.getFileName().toString().endsWith(FILE_EXTENSION)).toList());
            files.sort(Path::compareTo);
            for (Path file : files) {
                Document doc = Document.from(Files.readString(file),
                        new Metadata().put(METADATA_FILE_NAME, file.getFileName().toString()));
                all.addAll(DocumentSplitters.recursive(SEGMENT_MAX_CHARS, SEGMENT_OVERLAP_CHARS).split(doc));
            }
        } catch (IOException e) {
            throw new IllegalStateException("加载语料失败", e);
        }
        return all;
    }
}
