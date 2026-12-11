package com.anthony.comprag.experiments;

import com.anthony.comprag.retrieval.Bm25Index;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallzhv15.BgeSmallZhV15EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.pgvector.PgVectorEmbeddingStore;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/**
 * pgvector 500 排查二阶段：完整复刻 RetrievalService 混合链路（分段打印定位炸点）。
 */
public class PgVectorDiagnosis {

    private static final int CANDIDATES_EACH = 5;
    private static final int RRF_K = 60;
    private static final double SECONDARY_GATE = 0.57;

    public static void main(String[] args) throws Exception {
        EmbeddingModel model = new BgeSmallZhV15EmbeddingModel();
        EmbeddingStore<TextSegment> store = PgVectorEmbeddingStore.builder()
                .host("localhost").port(5433).database("comprag")
                .user("comprag").password("comprag123")
                .table("compliance_segments").dimension(512)
                .build();

        // 重建 BM25（与应用启动入库同源：corpus 文件）
        List<TextSegment> segments = loadCorpusSegments();
        Bm25Index bm25 = new Bm25Index();
        bm25.addAll(segments);
        bm25.build();
        System.out.println("[阶段0] BM25 索引就绪: " + segments.size() + " 切片");

        String[] queries = {"贷款前要做哪些调查", "信用卡年费怎么收"};
        for (String query : queries) {
            System.out.println("\n===== 查询: " + query + " =====");
            try {
                Embedding q = model.embed(query).content();
                System.out.println("[阶段1] 问题嵌入 OK");

                List<EmbeddingMatch<TextSegment>> vTop = store
                        .search(EmbeddingSearchRequest.builder()
                                .queryEmbedding(q).maxResults(CANDIDATES_EACH).build())
                        .matches();
                System.out.println("[阶段2] PG向量查询 OK, 候选=" + vTop.size());

                List<Bm25Index.Scored> bTop = bm25.search(query, CANDIDATES_EACH);
                System.out.println("[阶段3] BM25查询 OK, 候选=" + bTop.size());

                List<TextSegment> fused = rrfFuse(vTop, bTop);
                System.out.println("[阶段4] RRF融合 OK, 融合池=" + fused.size());

                int passed = 0;
                for (TextSegment segment : fused) {
                    Embedding segEmb = model.embed(segment.text()).content();
                    double score = cosine(q, segEmb);
                    if (score >= SECONDARY_GATE) {
                        passed++;
                    }
                }
                System.out.println("[阶段5] 二次验证 OK, 过闸=" + passed + "（0=应拒答）");
            } catch (Exception e) {
                System.out.println("!!!! 炸在这一段 !!!!");
                e.printStackTrace();
            }
        }
    }

    private static List<TextSegment> rrfFuse(List<EmbeddingMatch<TextSegment>> vTop,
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

    private static double cosine(Embedding a, Embedding b) {
        float[] va = a.vector();
        float[] vb = b.vector();
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < va.length; i++) {
            dot += va[i] * vb[i];
            na += va[i] * va[i];
            nb += vb[i] * vb[i];
        }
        return dot / (Math.sqrt(na) * Math.sqrt(nb));
    }

    private static List<TextSegment> loadCorpusSegments() throws Exception {
        List<TextSegment> all = new ArrayList<>();
        try (Stream<Path> paths = Files.list(Path.of("corpus"))) {
            List<Path> files = new ArrayList<>(paths
                    .filter(p -> p.getFileName().toString().endsWith(".txt")).toList());
            files.sort(Path::compareTo);
            for (Path f : files) {
                Document doc = Document.from(Files.readString(f),
                        new Metadata().put("file_name", f.getFileName().toString()));
                all.addAll(DocumentSplitters.recursive(300, 30).split(doc));
            }
        }
        return all;
    }
}
