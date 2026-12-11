package com.anthony.comprag.retrieval;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * 检索层（混合检索版）：向量Top5 + BM25 Top5 → RRF 融合 → 二次向量验证。
 *
 * 演进记录：
 * v1 纯向量 + 0.80 静态闸门（v2评测 5/9，漏召回/错文件两类失败）
 * v2 混合检索（实验 6/9）：RRF 融合后向量分分布压缩（正确命中 0.54~0.75，负面 0.40~0.54），
 *    原 0.80 静态闸门失效 → 改为对融合结果做二次向量验证，闸门按实测分布校准为 0.57
 *    （依据 HybridRetrievalExperiment 2026-11-13 数据：正确命中 ≥0.60，负面 ≤0.543，取中间）
 */
@Service
public class RetrievalService {

    private static final int TOP_K = 4;
    private static final int CANDIDATES_EACH = 5;
    /**
     * RRF 缓冲值。k=60 为当前基线；甜点值待 RrfTuningExperiment 扫描结果回填
     * （初步预期 k 调小可救回"单榜冠军"探针，见 week06 Day2 讲义）。
     */
    private static final int RRF_K = 60;
    /**
     * 二次向量验证闸门：0.60（融合结果分布实测校准）。
     * 依据 HybridRetrievalExperiment 数据：正确命中向量分 ≥0.60，负面探针 ≤0.543。
     * 实证调整（2026-12-11）：0.57 时"信用卡年费"类库外题以 0.5x 过闸，硬拒答退化为软拒答；
     * 提至 0.60 恢复硬拒答（正确命中最低 0.6117 仍在闸上）。已知局限：余量仅 ~0.07，
     * 第 7 周 Rerank 精排是终局方案。
     */
    private static final double SECONDARY_GATE = 0.60;
    private static final String METADATA_FILE_NAME = "file_name";
    private static final String UNKNOWN_SOURCE = "(未知来源)";

    private final EmbeddingModel embeddingModel;
    private final EmbeddingStore<TextSegment> embeddingStore;
    private final Bm25Index bm25Index;

    public RetrievalService(EmbeddingModel embeddingModel,
                            EmbeddingStore<TextSegment> embeddingStore,
                            Bm25Index bm25Index) {
        this.embeddingModel = embeddingModel;
        this.embeddingStore = embeddingStore;
        this.bm25Index = bm25Index;
    }

    /** 一次检索命中：来源文件 + 向量分（二次验证后的）+ 原文 */
    public record RetrievalHit(String file, double score, String text) {}

    public List<RetrievalHit> search(String query) {
        Embedding queryEmbedding = embeddingModel.embed(query).content();

        // 两榜各取 Top5
        List<EmbeddingMatch<TextSegment>> vTop = embeddingStore
                .search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(queryEmbedding)
                        .maxResults(CANDIDATES_EACH)
                        .build())
                .matches();
        List<Bm25Index.Scored> bTop = bm25Index.search(query, CANDIDATES_EACH);

        // RRF 融合排名（BM25 永远有第一名，融合后不再有天然零命中）
        List<TextSegment> fused = rrfFuse(vTop, bTop);

        // 二次向量验证：融合候选逐一过闸，凑齐 TOP_K；全被拦下 = 拒答（防线转移至此）
        List<RetrievalHit> hits = new ArrayList<>();
        Embedding segmentEmbedding = null;
        for (TextSegment segment : fused) {
            if (hits.size() >= TOP_K) {
                break;
            }
            segmentEmbedding = embeddingModel.embed(segment.text()).content();
            double score = cosine(queryEmbedding, segmentEmbedding);
            if (score >= SECONDARY_GATE) {
                hits.add(new RetrievalHit(sourceFile(segment), score, segment.text()));
            }
        }
        return hits;
    }

    /** RRF：score(d) = Σ 1/(k + rank)，返回融合排名（完整排序，供二次验证遍历） */
    private List<TextSegment> rrfFuse(List<EmbeddingMatch<TextSegment>> vTop,
                                      List<Bm25Index.Scored> bTop) {
        Map<TextSegment, Double> fused = new HashMap<>();
        for (int rank = 1; rank <= vTop.size(); rank++) {
            fused.merge(vTop.get(rank - 1).embedded(), 1.0 / (RRF_K + rank), Double::sum);
        }
        for (int rank = 1; rank <= bTop.size(); rank++) {
            fused.merge(bTop.get(rank - 1).doc(), 1.0 / (RRF_K + rank), Double::sum);
        }
        return fused.entrySet().stream()
                .sorted(Map.Entry.<TextSegment, Double>comparingByValue().reversed())
                .map(Map.Entry::getKey)
                .toList();
    }

    private double cosine(Embedding a, Embedding b) {
        float[] va = a.vector();
        float[] vb = b.vector();
        double dot = 0;
        double na = 0;
        double nb = 0;
        for (int i = 0; i < va.length; i++) {
            dot += va[i] * vb[i];
            na += va[i] * va[i];
            nb += vb[i] * vb[i];
        }
        return dot / (Math.sqrt(na) * Math.sqrt(nb));
    }

    private String sourceFile(TextSegment segment) {
        String file = segment.metadata().getString(METADATA_FILE_NAME);
        return file != null ? file : UNKNOWN_SOURCE;
    }
}
