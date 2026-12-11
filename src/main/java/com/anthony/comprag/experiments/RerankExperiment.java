package com.anthony.comprag.experiments;

import com.anthony.comprag.retrieval.Bm25Index;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallzhv15.BgeSmallZhV15EmbeddingModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * 第 7 周 Day 1：LLM-as-Reranker——混合召回 Top10 → DeepSeek 逐段打分(0-10) → 重排。
 * before = 生产现状(RRF k=60, 6/9)；after = Rerank 后。靶子：01放贷探针 + 贴闸门命中。
 */
public class RerankExperiment {

    private static final String BASE_URL = "https://api.deepseek.com";
    private static final String MODEL_NAME = "deepseek-chat";
    private static final String API_KEY_ENV = "DEEPSEEK_API_KEY";

    private static final int RECALL_EACH = 5;        // 每榜召回数
    private static final int RERANK_CANDIDATES = 10; // 进入精排的候选上限
    private static final int RRF_K = 60;
    private static final double TEMP_DETERMINISTIC = 0.0;
    private static final Pattern SCORE_PAIR = Pattern.compile("\\{\"id\"\\s*:\\s*(\\d+)\\s*,\\s*\"score\"\\s*:\\s*(\\d+)\\}");

    record Probe(String question, String expectedFilePrefix) {}

    private static final List<Probe> PROBES = List.of(
            new Probe("放贷之前银行要去实地看看吗", "01"),
            new Probe("给客户卖理财之前要先给他做测评吗", "02"),
            new Probe("一天存5万现金银行要上报吗", "03"),
            new Probe("拉存款送东西违规吗", "04"),
            new Probe("欠款人不还钱银行能骚扰他家人吗", "05"),
            new Probe("客户买完保险几天内能无理由退吗", "06"),
            new Probe("客户投诉了找不到人管怎么办", "07"),
            new Probe("把银行卡借给别人用会怎么样", "08"),
            new Probe("贷款收不回来在账上怎么记", "09")
    );

    public static void main(String[] args) throws Exception {
        String apiKey = System.getenv(API_KEY_ENV);
        if (apiKey == null || apiKey.isBlank()) {
            System.out.println("缺少环境变量 " + API_KEY_ENV);
            return;
        }
        EmbeddingModel embedModel = new BgeSmallZhV15EmbeddingModel();
        ChatModel chatModel = OpenAiChatModel.builder()
                .baseUrl(BASE_URL).apiKey(apiKey).modelName(MODEL_NAME)
                .temperature(TEMP_DETERMINISTIC).build();

        List<TextSegment> segments = loadCorpusSegments();
        InMemoryEmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
        store.addAll(embedModel.embedAll(segments).content(), segments);
        Bm25Index bm25 = new Bm25Index();
        bm25.addAll(segments);
        bm25.build();

        int beforeHits = 0;
        int afterHits = 0;
        for (Probe probe : PROBES) {
            Embedding q = embedModel.embed(probe.question()).content();
            List<EmbeddingMatch<TextSegment>> vTop = store.search(EmbeddingSearchRequest.builder()
                    .queryEmbedding(q).maxResults(RECALL_EACH).build()).matches();
            List<Bm25Index.Scored> bTop = bm25.search(probe.question(), RECALL_EACH);
            List<TextSegment> recalled = rrfFuse(vTop, bTop, RERANK_CANDIDATES);

            String beforeFile = fileOf(recalled.get(0));
            boolean before = beforeFile.startsWith(probe.expectedFilePrefix());

            TextSegment reranked = rerank(chatModel, probe.question(), recalled);
            String afterFile = reranked != null ? fileOf(reranked) : "(rerank失败)";
            boolean after = reranked != null && afterFile.startsWith(probe.expectedFilePrefix());

            beforeHits += before ? 1 : 0;
            afterHits += after ? 1 : 0;
            System.out.printf("%s%s %s → before: %s | after: %s%n",
                    before ? "✓" : "✗", after ? "✓" : "✗", probe.question(), beforeFile, afterFile);
        }
        System.out.printf("%n===== 结论：RRF(粗排) %d/9 → Rerank(精排) %d/9 =====%n", beforeHits, afterHits);
    }

    /** LLM-as-Reranker：候选编号给模型逐段打 0-10 相关性分，返回最高分段落 */
    static TextSegment rerank(ChatModel chatModel, String question, List<TextSegment> candidates) {
        StringBuilder sb = new StringBuilder();
        sb.append("问题：").append(question).append("\n\n候选段落：\n");
        for (int i = 0; i < candidates.size(); i++) {
            String text = candidates.get(i).text().replace("\n", " ");
            sb.append("【id=").append(i + 1).append("】").append(text, 0, Math.min(150, text.length())).append("\n");
        }
        sb.append("\n对每个候选段落与问题的相关性打分（0-10，10=直接回答该问题，0=完全无关）。")
          .append("只输出JSON数组，格式：[{\"id\":1,\"score\":8},{\"id\":2,\"score\":3}]，不要输出其他内容。");

        String response = chatModel.chat(sb.toString());
        Map<Integer, Integer> scores = new HashMap<>();
        Matcher m = SCORE_PAIR.matcher(response);
        while (m.find()) {
            scores.put(Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2)));
        }
        if (scores.isEmpty()) {
            return null; // 解析失败视为 rerank 失败（生产应重试/降级，这里教学从简）
        }
        int bestId = -1;
        int bestScore = -1;
        for (int i = 1; i <= candidates.size(); i++) {
            int s = scores.getOrDefault(i, 0);
            if (s > bestScore) {
                bestScore = s;
                bestId = i;
            }
        }
        return candidates.get(bestId - 1);
    }

    private static List<TextSegment> rrfFuse(List<EmbeddingMatch<TextSegment>> vTop,
                                             List<Bm25Index.Scored> bTop, int limit) {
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
                .limit(limit)
                .toList();
    }

    private static String fileOf(TextSegment segment) {
        String file = segment.metadata().getString("file_name");
        return file != null ? file : "(未知来源)";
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
