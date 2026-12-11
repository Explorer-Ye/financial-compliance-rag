package com.anthony.comprag.retrieval;

import dev.langchain4j.data.segment.TextSegment;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * 生产版 BM25 索引（bigram 分词）。
 * 生命周期：启动入库阶段 addAll → build，此后只读（请求线程并发安全）。
 * 来源：从 HybridRetrievalExperiment 实验代码提升——实验证明其与向量检索互补（救回字面探针）。
 */
@Component
public class Bm25Index {

    private static final double BM25_K1 = 1.2;
    private static final double BM25_B = 0.75;

    public record Scored(TextSegment doc, double score) {}

    private final List<TextSegment> docs = new ArrayList<>();
    private List<Map<String, Integer>> termFreqs = List.of();
    private Map<String, Integer> docFreq = Map.of();
    private int[] lengths = new int[0];
    private double avgLength = 1.0;

    /** 入库阶段追加切片（build 前调用） */
    public synchronized void addAll(List<TextSegment> segments) {
        docs.addAll(segments);
    }

    /** 入库完成后一次性构建索引（计算 TF/IDF/长度统计） */
    public synchronized void build() {
        List<Map<String, Integer>> tfs = new ArrayList<>();
        for (TextSegment doc : docs) {
            Map<String, Integer> tf = new HashMap<>();
            for (String token : bigrams(doc.text())) {
                tf.merge(token, 1, Integer::sum);
            }
            tfs.add(tf);
        }
        Map<String, Integer> df = new HashMap<>();
        for (Map<String, Integer> tf : tfs) {
            for (String term : tf.keySet()) {
                df.merge(term, 1, Integer::sum);
            }
        }
        this.termFreqs = tfs;
        this.docFreq = df;
        this.lengths = tfs.stream().mapToInt(m -> m.values().stream().mapToInt(Integer::intValue).sum()).toArray();
        this.avgLength = docs.isEmpty() ? 1.0
                : lengths.length == 0 ? 1.0
                : java.util.Arrays.stream(lengths).average().orElse(1.0);
    }

    /** BM25 检索：返回得分降序的前 topK */
    public synchronized List<Scored> search(String query, int topK) {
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
                double norm = 1 - BM25_B + BM25_B * lengths[i] / avgLength;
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
