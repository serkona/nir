package ru.itmo.seismic;

import ru.itmo.seismic.bruteforce.BruteForceKnn;
import ru.itmo.seismic.core.KnnIndex;
import ru.itmo.seismic.core.SearchResult;
import ru.itmo.seismic.core.SparseVector;
import ru.itmo.seismic.lsh.LshBlockConfig;
import ru.itmo.seismic.lsh.LshBlockSeismicKnnIndex;
import ru.itmo.seismic.lshbuild.LshBuildConfig;
import ru.itmo.seismic.lshbuild.LshBuildSeismicKnnIndex;
import ru.itmo.seismic.seismic.SeismicConfig;
import ru.itmo.seismic.seismic.SeismicKnnIndex;

import java.io.BufferedReader;
import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.InputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.DecimalFormat;
import java.text.DecimalFormatSymbols;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.zip.GZIPInputStream;

public final class BenchmarkApp {
    private static final int BINARY_MAGIC = 0x53564543;
    private static final int BINARY_VERSION = 1;
    private static final double T_975_DF4 = 2.7764451051977987;
    private static final DecimalFormat DF = new DecimalFormat("0.000", DecimalFormatSymbols.getInstance(Locale.US));

    private BenchmarkApp() {
    }

    public static void main(String[] args) throws Exception {
        Config config = Config.parse(args);
        Dataset dataset = Dataset.load(config);
        if (config.exactGroundTruth && dataset.groundTruth == null) {
            dataset = dataset.withGroundTruth(computeExactGroundTruth(dataset, config.k));
        }

        // Warmup
        for (int w = 0; w < config.warmupRuns; w++) {
            System.out.println("warmup " + (w + 1) + "/" + config.warmupRuns + "...");
            System.gc();
            KnnIndex idx = createIndex(config);
            idx.build(dataset.documents);
            for (SparseVector query : dataset.queries) {
                idx.search(query, config.k);
            }
        }

        List<RunMetrics> runs = new ArrayList<>();
        long checksum = 0;
        for (int run = 1; run <= config.runs; run++) {
            System.gc();
            KnnIndex index = createIndex(config);
            long buildStart = System.nanoTime();
            index.build(dataset.documents);
            long buildNanos = System.nanoTime() - buildStart;
            long queryStart = System.nanoTime();
            double recallSum = 0.0;
            int queryIndex = 0;
            for (SparseVector query : dataset.queries) {
                List<SearchResult> results = index.search(query, config.k);
                recallSum += dataset.recallAt(queryIndex, results, config.k);
                for (SearchResult result : results) {
                    checksum = checksum * 31 + result.id();
                }
                queryIndex++;
            }
            long queryNanos = System.nanoTime() - queryStart;
            RunMetrics metrics = RunMetrics.of(
                    run,
                    buildNanos,
                    queryNanos,
                    dataset.queries.size(),
                    index.estimatedBytes(),
                    recallSum / dataset.queries.size());
            runs.add(metrics);
            System.out.println(metrics.toConsoleLine());
        }

        Summary summary = Summary.of(runs);
        System.out.println();
        System.out.println(summary.toConsoleBlock());
        System.out.println("checksum=" + checksum);
        if (config.outputPath != null) {
            writeTsv(config.outputPath, config, dataset, runs, summary, checksum);
        }
    }

    private static KnnIndex createIndex(Config config) {
        return switch (config.algorithm) {
            case "bruteforce"         -> new BruteForceKnn();
            case "seismic"            -> new SeismicKnnIndex(config.seismicConfig);
            case "lsh-block-seismic"  -> new LshBlockSeismicKnnIndex(config.lshBlockConfig);
            case "lsh-build-seismic"  -> new LshBuildSeismicKnnIndex(config.lshBuildConfig);
            default -> throw new IllegalArgumentException("Unknown --algorithm: " + config.algorithm);
        };
    }

    private static int[][] computeExactGroundTruth(Dataset dataset, int k) {
        System.out.println("Computing exact ground truth with brute-force baseline...");
        BruteForceKnn exact = new BruteForceKnn();
        exact.build(dataset.documents);
        int[][] groundTruth = new int[dataset.queries.size()][k];
        for (int i = 0; i < dataset.queries.size(); i++) {
            List<SearchResult> results = exact.search(dataset.queries.get(i), k);
            for (int j = 0; j < k; j++) {
                groundTruth[i][j] = j < results.size() ? Math.toIntExact(results.get(j).id()) : -1;
            }
        }
        return groundTruth;
    }

    private static void writeTsv(
            Path outputPath,
            Config config,
            Dataset dataset,
            List<RunMetrics> runs,
            Summary summary,
            long checksum
    ) throws IOException {
        Path parent = outputPath.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        try (BufferedWriter writer = Files.newBufferedWriter(outputPath, StandardCharsets.UTF_8)) {
            writer.write("# algorithm\t" + config.algorithm + "\n");
            writer.write("# documents\t" + dataset.documents.size() + "\n");
            writer.write("# queries\t" + dataset.queries.size() + "\n");
            writer.write("# k\t" + config.k + "\n");
            writer.write("# runs\t" + config.runs + "\n");
            writer.write("# checksum\t" + checksum + "\n");
            writer.write("run\tbuild_ms\tquery_total_ms\tavg_query_us\tqps\testimated_memory_bytes\trecall_at_k\n");
            for (RunMetrics run : runs) {
                writer.write(run.run + "\t"
                        + run.buildMs + "\t"
                        + run.queryTotalMs + "\t"
                        + run.avgQueryMicros + "\t"
                        + run.qps + "\t"
                        + run.estimatedMemoryBytes + "\t"
                        + run.recallAtK + "\n");
            }
            writer.write("summary_metric\tmean\tstddev\tci95_half_width\n");
            writer.write(summary.tsvLine("build_ms", summary.buildMs));
            writer.write(summary.tsvLine("query_total_ms", summary.queryTotalMs));
            writer.write(summary.tsvLine("avg_query_us", summary.avgQueryMicros));
            writer.write(summary.tsvLine("qps", summary.qps));
            writer.write(summary.tsvLine("estimated_memory_bytes", summary.estimatedMemoryBytes));
            writer.write(summary.tsvLine("recall_at_k", summary.recallAtK));
        }
    }

    static final class Dataset {
        private final List<SparseVector> documents;
        private final List<SparseVector> queries;
        private final int[][] groundTruth;

        Dataset(List<SparseVector> documents, List<SparseVector> queries, int[][] groundTruth) {
            this.documents = documents;
            this.queries = queries;
            this.groundTruth = groundTruth;
        }

        private Dataset withGroundTruth(int[][] newGroundTruth) {
            return new Dataset(documents, queries, newGroundTruth);
        }

        private static Dataset load(Config config) throws IOException {
            if (config.datasetDir != null) {
                return fromBinaryDir(config);
            }
            if (config.documentsPath != null) {
                return fromJsonl(config);
            }
            return synthetic(config);
        }

        private static Dataset synthetic(Config config) {
            Random random = new Random(config.seed);
            List<SparseVector> documents = new ArrayList<>(config.syntheticDocs);
            List<SparseVector> queries = new ArrayList<>(config.syntheticQueries);

            for (int i = 0; i < config.syntheticDocs; i++) {
                documents.add(randomVector(i, config.dim, config.docNnz, random));
            }
            for (int i = 0; i < config.syntheticQueries; i++) {
                queries.add(randomVector(i, config.dim, config.queryNnz, random));
            }
            return new Dataset(documents, queries, null);
        }

        private static SparseVector randomVector(long id, int dim, int nnz, Random random) {
            if (nnz > dim) {
                throw new IllegalArgumentException("nnz must be <= dim");
            }
            Set<Integer> used = new HashSet<>();
            int[] dimensions = new int[nnz];
            float[] values = new float[nnz];
            int i = 0;
            while (i < nnz) {
                int d = random.nextInt(dim);
                if (used.add(d)) {
                    dimensions[i] = d;
                    values[i] = 0.1f + random.nextFloat();
                    i++;
                }
            }
            return SparseVector.sorted(id, dimensions, values);
        }

        private static Dataset fromJsonl(Config config) throws IOException {
            Vocabulary vocabulary = new Vocabulary();
            List<SparseVector> documents = readJsonl(config.documentsPath, vocabulary, true, config.maxDocuments);
            List<SparseVector> queries = readJsonl(config.queriesPath, vocabulary, false, config.maxQueries);
            return new Dataset(documents, queries, null);
        }

        private static Dataset fromBinaryDir(Config config) throws IOException {
            List<SparseVector> documents = readBinaryVectors(config.datasetDir.resolve("documents.fbin"), Integer.MAX_VALUE);
            List<SparseVector> queries = readBinaryVectors(config.datasetDir.resolve("queries.fbin"), config.maxQueries);
            Path groundTruthPath = config.datasetDir.resolve("groundtruth.ibin");
            int[][] groundTruth = Files.exists(groundTruthPath)
                    ? readGroundTruth(groundTruthPath, queries.size())
                    : null;
            return new Dataset(documents, queries, groundTruth);
        }

        private static List<SparseVector> readBinaryVectors(Path path, int maxVectors) throws IOException {
            try (DataInputStream input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
                checkHeader(input);
                int count = input.readInt();
                int dim = input.readInt();
                int limit = Math.min(count, maxVectors);
                int[] dimensions = new int[dim];
                for (int i = 0; i < dim; i++) {
                    dimensions[i] = i;
                }
                ArrayList<SparseVector> vectors = new ArrayList<>(limit);
                for (int i = 0; i < count; i++) {
                    long id = input.readLong();
                    float[] values = new float[dim];
                    for (int j = 0; j < dim; j++) {
                        values[j] = input.readFloat();
                    }
                    if (i < limit) {
                        vectors.add(new SparseVector(id, dimensions, values));
                    }
                }
                return vectors;
            }
        }

        private static int[][] readGroundTruth(Path path, int maxQueries) throws IOException {
            try (DataInputStream input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
                checkHeader(input);
                int queryCount = input.readInt();
                int neighborCount = input.readInt();
                int limit = Math.min(queryCount, maxQueries);
                int[][] groundTruth = new int[limit][neighborCount];
                for (int i = 0; i < queryCount; i++) {
                    for (int j = 0; j < neighborCount; j++) {
                        int neighbor = input.readInt();
                        if (i < limit) {
                            groundTruth[i][j] = neighbor;
                        }
                    }
                }
                return groundTruth;
            }
        }

        private static void checkHeader(DataInputStream input) throws IOException {
            int magic = input.readInt();
            int version = input.readInt();
            if (magic != BINARY_MAGIC || version != BINARY_VERSION) {
                throw new IOException("Unsupported binary format");
            }
        }

        private double recallAt(int queryIndex, List<SearchResult> results, int k) {
            if (groundTruth == null || queryIndex >= groundTruth.length) {
                return 1.0;
            }
            int[] truth = groundTruth[queryIndex];
            int truthLimit = Math.min(k, truth.length);
            HashSet<Long> expected = new HashSet<>(truthLimit * 2);
            for (int i = 0; i < truthLimit; i++) {
                if (truth[i] >= 0) {
                    expected.add((long) truth[i]);
                }
            }
            int hits = 0;
            int resultLimit = Math.min(k, results.size());
            for (int i = 0; i < resultLimit; i++) {
                if (expected.contains(results.get(i).id())) {
                    hits++;
                }
            }
            return hits / (double) truthLimit;
        }

        private static List<SparseVector> readJsonl(Path path, Vocabulary vocabulary, boolean growVocabulary, int maxVectors) throws IOException {
            if (path == null) {
                throw new IllegalArgumentException("Both --documents and --queries must be provided for JSONL mode");
            }
            List<SparseVector> vectors = new ArrayList<>();
            try (BufferedReader reader = new BufferedReader(new java.io.InputStreamReader(openPossiblyGzipped(path), StandardCharsets.UTF_8))) {
                String line;
                long fallbackId = 0;
                while (vectors.size() < maxVectors && (line = reader.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty()) {
                        continue;
                    }
                    vectors.add(parseVector(line, fallbackId++, vocabulary, growVocabulary));
                }
            }
            return vectors;
        }

        private static InputStream openPossiblyGzipped(Path path) throws IOException {
            InputStream input = Files.newInputStream(path);
            if (path.getFileName().toString().endsWith(".gz")) {
                return new GZIPInputStream(input);
            }
            return input;
        }

        private static SparseVector parseVector(String json, long fallbackId, Vocabulary vocabulary, boolean growVocabulary) {
            long id = parseId(json, fallbackId);
            int vectorKey = json.indexOf("\"vector\"");
            if (vectorKey < 0) {
                throw new IllegalArgumentException("Missing vector field: " + json);
            }
            int open = json.indexOf('{', vectorKey);
            int close = findMatchingBrace(json, open);
            String object = json.substring(open + 1, close);

            ArrayList<Integer> dimensions = new ArrayList<>();
            ArrayList<Float> values = new ArrayList<>();
            int i = 0;
            while (i < object.length()) {
                i = skipWhitespaceAndCommas(object, i);
                if (i >= object.length()) {
                    break;
                }
                if (object.charAt(i) != '"') {
                    throw new IllegalArgumentException("Expected quoted token near: " + object.substring(i));
                }
                int keyEnd = findStringEnd(object, i + 1);
                String token = unescapeJsonString(object.substring(i + 1, keyEnd));
                i = skipWhitespace(object, keyEnd + 1);
                if (i >= object.length() || object.charAt(i) != ':') {
                    throw new IllegalArgumentException("Expected ':' after token " + token);
                }
                i = skipWhitespace(object, i + 1);
                int valueStart = i;
                while (i < object.length() && ",}".indexOf(object.charAt(i)) < 0 && !Character.isWhitespace(object.charAt(i))) {
                    i++;
                }
                float value = Float.parseFloat(object.substring(valueStart, i));
                int dim = vocabulary.id(token, growVocabulary);
                if (dim >= 0) {
                    dimensions.add(dim);
                    values.add(value);
                }
            }

            int[] dimArray = new int[dimensions.size()];
            float[] valueArray = new float[values.size()];
            for (int j = 0; j < dimensions.size(); j++) {
                dimArray[j] = dimensions.get(j);
                valueArray[j] = values.get(j);
            }
            return SparseVector.sorted(id, dimArray, valueArray);
        }

        private static long parseId(String json, long fallbackId) {
            int idKey = json.indexOf("\"id\"");
            if (idKey < 0) {
                return fallbackId;
            }
            int colon = json.indexOf(':', idKey);
            int start = skipWhitespace(json, colon + 1);
            int end = start;
            while (end < json.length() && (json.charAt(end) == '-' || Character.isDigit(json.charAt(end)))) {
                end++;
            }
            if (end == start) {
                return fallbackId;
            }
            return Long.parseLong(json.substring(start, end));
        }

        private static int findMatchingBrace(String text, int open) {
            int depth = 0;
            boolean inString = false;
            boolean escaped = false;
            for (int i = open; i < text.length(); i++) {
                char c = text.charAt(i);
                if (inString) {
                    if (escaped) {
                        escaped = false;
                    } else if (c == '\\') {
                        escaped = true;
                    } else if (c == '"') {
                        inString = false;
                    }
                } else if (c == '"') {
                    inString = true;
                } else if (c == '{') {
                    depth++;
                } else if (c == '}') {
                    depth--;
                    if (depth == 0) {
                        return i;
                    }
                }
            }
            throw new IllegalArgumentException("Unclosed vector object");
        }

        private static int findStringEnd(String text, int start) {
            boolean escaped = false;
            for (int i = start; i < text.length(); i++) {
                char c = text.charAt(i);
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    return i;
                }
            }
            throw new IllegalArgumentException("Unclosed JSON string");
        }

        private static int skipWhitespaceAndCommas(String text, int start) {
            int i = start;
            while (i < text.length() && (Character.isWhitespace(text.charAt(i)) || text.charAt(i) == ',')) {
                i++;
            }
            return i;
        }

        private static int skipWhitespace(String text, int start) {
            int i = start;
            while (i < text.length() && Character.isWhitespace(text.charAt(i))) {
                i++;
            }
            return i;
        }

        private static String unescapeJsonString(String text) {
            if (text.indexOf('\\') < 0) {
                return text;
            }
            StringBuilder out = new StringBuilder(text.length());
            boolean escaped = false;
            for (int i = 0; i < text.length(); i++) {
                char c = text.charAt(i);
                if (!escaped) {
                    if (c == '\\') {
                        escaped = true;
                    } else {
                        out.append(c);
                    }
                    continue;
                }
                switch (c) {
                    case '"':
                    case '\\':
                    case '/':
                        out.append(c);
                        break;
                    case 'b':
                        out.append('\b');
                        break;
                    case 'f':
                        out.append('\f');
                        break;
                    case 'n':
                        out.append('\n');
                        break;
                    case 'r':
                        out.append('\r');
                        break;
                    case 't':
                        out.append('\t');
                        break;
                    default:
                        out.append(c);
                        break;
                }
                escaped = false;
            }
            return out.toString();
        }
    }

    private static final class Vocabulary {
        private final Map<String, Integer> ids = new HashMap<>();

        private int id(String token, boolean grow) {
            Integer existing = ids.get(token);
            if (existing != null) {
                return existing;
            }
            if (!grow) {
                return -1;
            }
            int next = ids.size();
            ids.put(token, next);
            return next;
        }
    }

    private static final class Config {
        private String algorithm = "bruteforce";
        private int runs = 5;
        private int warmupRuns = 1;
        private int k = 10;
        private int syntheticDocs = 10_000;
        private int syntheticQueries = 100;
        private int dim = 100_000;
        private int docNnz = 64;
        private int queryNnz = 32;
        private long seed = 42L;
        private Path documentsPath;
        private Path queriesPath;
        private Path datasetDir;
        private Path outputPath;
        private int maxQueries = Integer.MAX_VALUE;
        private int maxDocuments = Integer.MAX_VALUE;
        private boolean exactGroundTruth;
        private SeismicConfig seismicConfig = SeismicConfig.defaultConfig();
        private LshBlockConfig lshBlockConfig = LshBlockConfig.defaultConfig();
        private LshBuildConfig lshBuildConfig = LshBuildConfig.defaultConfig();

        private static Config parse(String[] args) {
            Config config = new Config();
            for (int i = 0; i < args.length; i++) {
                String arg = args[i];
                String value = i + 1 < args.length ? args[++i] : null;
                if (value == null || value.startsWith("--")) {
                    throw new IllegalArgumentException("Missing value for " + arg);
                }
                switch (arg) {
                    case "--algorithm":
                        config.algorithm = value;
                        break;
                    case "--runs":
                        config.runs = Integer.parseInt(value);
                        break;
                    case "--warmup-runs":
                        config.warmupRuns = Integer.parseInt(value);
                        break;
                    case "--k":
                        config.k = Integer.parseInt(value);
                        break;
                    case "--synthetic-docs":
                        config.syntheticDocs = Integer.parseInt(value);
                        break;
                    case "--synthetic-queries":
                        config.syntheticQueries = Integer.parseInt(value);
                        break;
                    case "--dim":
                        config.dim = Integer.parseInt(value);
                        break;
                    case "--doc-nnz":
                        config.docNnz = Integer.parseInt(value);
                        break;
                    case "--query-nnz":
                        config.queryNnz = Integer.parseInt(value);
                        break;
                    case "--seed":
                        config.seed = Long.parseLong(value);
                        break;
                    case "--documents":
                        config.documentsPath = Path.of(value);
                        break;
                    case "--queries":
                        config.queriesPath = Path.of(value);
                        break;
                    case "--dataset-dir":
                        config.datasetDir = Path.of(value);
                        break;
                    case "--max-queries":
                        config.maxQueries = Integer.parseInt(value);
                        break;
                    case "--max-documents":
                        config.maxDocuments = Integer.parseInt(value);
                        break;
                    case "--exact-groundtruth":
                        config.exactGroundTruth = Boolean.parseBoolean(value);
                        break;
                    case "--output":
                        config.outputPath = Path.of(value);
                        break;
                    case "--seismic-postings":
                        config.seismicConfig = config.seismicConfig.withNPostings(Integer.parseInt(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-block-size":
                        config.seismicConfig = config.seismicConfig.withBlockSize(Integer.parseInt(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-summary-components":
                        config.seismicConfig = config.seismicConfig.withSummaryComponents(Integer.parseInt(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-query-cut":
                        config.seismicConfig = config.seismicConfig.withQueryCut(Integer.parseInt(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-heap-factor":
                        config.seismicConfig = config.seismicConfig.withHeapFactor(Float.parseFloat(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-select-abs":
                        config.seismicConfig = config.seismicConfig.withSelectByAbsoluteValue(Boolean.parseBoolean(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--seismic-sort-first":
                        config.seismicConfig = config.seismicConfig.withSortFirstPostingList(Boolean.parseBoolean(value));
                        config.lshBlockConfig = config.lshBlockConfig.withSeismic(config.seismicConfig);
                        config.lshBuildConfig = config.lshBuildConfig.withSeismic(config.seismicConfig);
                        break;
                    case "--lsh-block-tables":
                        config.lshBlockConfig = config.lshBlockConfig.withNumTables(Integer.parseInt(value));
                        break;
                    case "--lsh-block-bits":
                        config.lshBlockConfig = config.lshBlockConfig.withHashBits(Integer.parseInt(value));
                        break;
                    case "--lsh-build-bits":
                        config.lshBuildConfig = config.lshBuildConfig.withLshHashBits(Integer.parseInt(value));
                        break;
                    case "--lsh-doc-bits":
                        break;
                    default:
                        throw new IllegalArgumentException("Unknown argument: " + arg);
                }
            }
            if (config.runs < 2) {
                throw new IllegalArgumentException("--runs must be at least 2 to estimate confidence intervals");
            }
            if (config.k <= 0) {
                throw new IllegalArgumentException("--k must be positive");
            }
            if ((config.documentsPath == null) != (config.queriesPath == null)) {
                throw new IllegalArgumentException("--documents and --queries must be provided together");
            }
            if (config.datasetDir != null && config.documentsPath != null) {
                throw new IllegalArgumentException("--dataset-dir cannot be combined with --documents/--queries");
            }
            return config;
        }
    }

    private static final class RunMetrics {
        private final int run;
        private final double buildMs;
        private final double queryTotalMs;
        private final double avgQueryMicros;
        private final double qps;
        private final long estimatedMemoryBytes;
        private final double recallAtK;

        private RunMetrics(int run, double buildMs, double queryTotalMs, double avgQueryMicros, double qps, long estimatedMemoryBytes, double recallAtK) {
            this.run = run;
            this.buildMs = buildMs;
            this.queryTotalMs = queryTotalMs;
            this.avgQueryMicros = avgQueryMicros;
            this.qps = qps;
            this.estimatedMemoryBytes = estimatedMemoryBytes;
            this.recallAtK = recallAtK;
        }

        private static RunMetrics of(int run, long buildNanos, long queryNanos, int queryCount, long estimatedMemoryBytes, double recallAtK) {
            double buildMs = buildNanos / 1_000_000.0;
            double queryTotalMs = queryNanos / 1_000_000.0;
            double avgQueryMicros = queryNanos / 1_000.0 / queryCount;
            double qps = queryCount / (queryNanos / 1_000_000_000.0);
            return new RunMetrics(run, buildMs, queryTotalMs, avgQueryMicros, qps, estimatedMemoryBytes, recallAtK);
        }

        private String toConsoleLine() {
            return "run=" + run
                    + " build_ms=" + DF.format(buildMs)
                    + " query_total_ms=" + DF.format(queryTotalMs)
                    + " avg_query_us=" + DF.format(avgQueryMicros)
                    + " qps=" + DF.format(qps)
                    + " memory_bytes=" + estimatedMemoryBytes
                    + " recall_at_k=" + DF.format(recallAtK);
        }
    }

    private static final class Estimate {
        private final double mean;
        private final double stddev;
        private final double ci95HalfWidth;

        private Estimate(double mean, double stddev, double ci95HalfWidth) {
            this.mean = mean;
            this.stddev = stddev;
            this.ci95HalfWidth = ci95HalfWidth;
        }
    }

    private static final class Summary {
        private final Estimate buildMs;
        private final Estimate queryTotalMs;
        private final Estimate avgQueryMicros;
        private final Estimate qps;
        private final Estimate estimatedMemoryBytes;
        private final Estimate recallAtK;

        private Summary(Estimate buildMs, Estimate queryTotalMs, Estimate avgQueryMicros, Estimate qps, Estimate estimatedMemoryBytes, Estimate recallAtK) {
            this.buildMs = buildMs;
            this.queryTotalMs = queryTotalMs;
            this.avgQueryMicros = avgQueryMicros;
            this.qps = qps;
            this.estimatedMemoryBytes = estimatedMemoryBytes;
            this.recallAtK = recallAtK;
        }

        private static Summary of(List<RunMetrics> runs) {
            return new Summary(
                    estimate(runs.stream().mapToDouble(r -> r.buildMs).toArray()),
                    estimate(runs.stream().mapToDouble(r -> r.queryTotalMs).toArray()),
                    estimate(runs.stream().mapToDouble(r -> r.avgQueryMicros).toArray()),
                    estimate(runs.stream().mapToDouble(r -> r.qps).toArray()),
                    estimate(runs.stream().mapToDouble(r -> r.estimatedMemoryBytes).toArray()),
                    estimate(runs.stream().mapToDouble(r -> r.recallAtK).toArray())
            );
        }

        private static Estimate estimate(double[] values) {
            double mean = 0.0;
            for (double value : values) {
                mean += value;
            }
            mean /= values.length;

            double variance = 0.0;
            for (double value : values) {
                double delta = value - mean;
                variance += delta * delta;
            }
            double stddev = Math.sqrt(variance / (values.length - 1));
            double ci = T_975_DF4 * stddev / Math.sqrt(values.length);
            return new Estimate(mean, stddev, ci);
        }

        private String toConsoleBlock() {
            return "summary build_ms=" + estimateText(buildMs)
                    + "\nsummary query_total_ms=" + estimateText(queryTotalMs)
                    + "\nsummary avg_query_us=" + estimateText(avgQueryMicros)
                    + "\nsummary qps=" + estimateText(qps)
                    + "\nsummary memory_bytes=" + estimateText(estimatedMemoryBytes)
                    + "\nsummary recall_at_k=" + estimateText(recallAtK);
        }

        private String tsvLine(String metric, Estimate estimate) {
            return metric + "\t" + estimate.mean + "\t" + estimate.stddev + "\t" + estimate.ci95HalfWidth + "\n";
        }

        private static String estimateText(Estimate estimate) {
            return DF.format(estimate.mean) + " +/- " + DF.format(estimate.ci95HalfWidth)
                    + " (stddev=" + DF.format(estimate.stddev) + ")";
        }
    }
}
