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
 * 第 6 周 Day 2：RRF 融合的 k 值调优——扫 k∈{60,30,10,5,1}，找甜点区。
 * 昨天 k=60 的发现：单榜冠军（放贷实地=BM25第1）被"两榜都在前五"的平庸者稀释。
 * 讲义：importTantlearing/weeks/week06-混合检索与pgvector/Day2-讲义-RRF的k旋钮.md
 */
public class RrfTuningExperiment {

    private static final String CORPUS_DIR = "corpus";
    private static final String FILE_EXTENSION = ".txt";
    private static final String METADATA_FILE_NAME = "file_name";
    private static final int SEGMENT_MAX_CHARS = 300;
    private static final int SEGMENT_OVERLAP_CHARS = 30;
    private static final int CANDIDATES_EACH = 5;
    private static final double BM25_K1 = 1.2;
    private static final double BM25_B = 0.75;
    private static final int[] RRF_K_VALUES = {60, 30, 10, 5, 1};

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

    /** 重点观察探针：k=60 时它是 BM25 第1名却被融合丢弃 */
    private static final String WATCH_PROBE_01 = "放贷之前银行要去实地看看吗";

    public static void main(String[] args) {
        EmbeddingModel model = new BgeSmallZhV15EmbeddingModel();
        List<TextSegment> segments = loadSegments();

        InMemoryEmbeddingStore<TextSegment> vectorStore = new InMemoryEmbeddingStore<>();
        vectorStore.addAll(model.embedAll(segments).content(), segments);
        HybridRetrievalExperiment.Bm25Index bm25 = HybridRetrievalExperiment.Bm25Index.build(segments);

        // 每个探针的两个排行榜只算一次，扫 k 只重算融合——省时且公平
        Map<String, List<EmbeddingMatch<TextSegment>>> vectorTopPerProbe = new HashMap<>();
        Map<String, List<HybridRetrievalExperiment.Bm25Index.Scored>> bm25TopPerProbe = new HashMap<>();
        for (Probe probe : POSITIVE_PROBES) {
            Embedding q = model.embed(probe.question()).content();
            vectorTopPerProbe.put(probe.question(), vectorStore.search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(q).maxResults(CANDIDATES_EACH).build()).matches());
            bm25TopPerProbe.put(probe.question(), bm25.search(probe.question(), CANDIDATES_EACH));
        }

        System.out.println("切片: " + segments.size() + " | 探针: " + POSITIVE_PROBES.size()
                + " | 每榜候选: Top" + CANDIDATES_EACH + "\n");
        System.out.printf("%-6s %10s %10s %18s%n", "k值", "文件命中", "段级命中", "观察探针(01放贷)去向");

        for (int k : RRF_K_VALUES) {
            int fileHits = 0;
            int segmentHits = 0;
            String watchResult = "";
            for (Probe probe : POSITIVE_PROBES) {
                TextSegment fused = rrfFuse(vectorTopPerProbe.get(probe.question()),
                        bm25TopPerProbe.get(probe.question()), k);
                boolean fileHit = fileOf(fused).startsWith(probe.expectedFilePrefix());
                boolean segmentHit = fileHit
                        && probe.expectedKeywords().stream().anyMatch(fused.text()::contains);
                fileHits += fileHit ? 1 : 0;
                segmentHits += segmentHit ? 1 : 0;
                if (probe.question().equals(WATCH_PROBE_01)) {
                    watchResult = fileHit ? "✓01" : "✗" + fileOf(fused).substring(0, 2);
                }
            }
            System.out.printf("k=%-4d %7d/%d %7d/%d %18s%n",
                    k, fileHits, POSITIVE_PROBES.size(), segmentHits, POSITIVE_PROBES.size(), watchResult);
        }

        System.out.println("\n>>> 观察三件事：");
        System.out.println("1. 命中随 k 变小是单调升还是有甜点再回落？（回落=BM25的错误冠军开始抢班夺权）");
        System.out.println("2. 01探针（放贷实地，BM25单榜冠军）在哪个 k 被救回？");
        System.out.println("3. 对比 k=60（昨天的 6/9）：最佳 k 提升多少？把最佳 k 记进笔记。");
    }

    private static TextSegment rrfFuse(List<EmbeddingMatch<TextSegment>> vTop,
                                       List<HybridRetrievalExperiment.Bm25Index.Scored> bTop, int k) {
        Map<TextSegment, Double> fused = new HashMap<>();
        for (int rank = 1; rank <= vTop.size(); rank++) {
            fused.merge(vTop.get(rank - 1).embedded(), 1.0 / (k + rank), Double::sum);
        }
        for (int rank = 1; rank <= bTop.size(); rank++) {
            fused.merge(bTop.get(rank - 1).doc(), 1.0 / (k + rank), Double::sum);
        }
        return fused.entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey)
                .orElseThrow();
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
