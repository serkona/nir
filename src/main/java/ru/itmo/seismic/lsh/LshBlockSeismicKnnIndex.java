package ru.itmo.seismic.lsh;

import ru.itmo.seismic.core.KnnIndex;
import ru.itmo.seismic.core.SearchResult;
import ru.itmo.seismic.core.SparseVector;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

public final class LshBlockSeismicKnnIndex implements KnnIndex {

    private final LshBlockConfig config;

    private List<SparseVector> documents = List.of();
    private PostingList[] postingLists = new PostingList[0];
    private int[] visitedMarks = new int[0];
    private int currentMark = 1;
    private long estimatedBytes;

    public LshBlockSeismicKnnIndex(LshBlockConfig config) {
        this.config = config;
    }

    @Override
    public String name() {
        return "lsh-block-seismic";
    }

    @Override
    public void build(List<SparseVector> documents) {
        this.documents = List.copyOf(documents);
        this.visitedMarks = new int[documents.size()];
        int dimension = inferDimension(documents);
        int capacity = Math.min(config.seismic().nPostings(), documents.size());

        BoundedPostingHeap[] heaps = new BoundedPostingHeap[dimension];
        for (int d = 0; d < dimension; d++) heaps[d] = new BoundedPostingHeap(capacity);

        for (int docId = 0; docId < documents.size(); docId++) {
            SparseVector v = documents.get(docId);
            int[] dims = v.dimensions();
            float[] vals = v.values();
            for (int i = 0; i < dims.length; i++) {
                int dim = dims[i];
                if (dim >= 0 && dim < dimension) {
                    float value = vals[i];
                    float priority = config.seismic().selectByAbsoluteValue()
                            ? Math.abs(value) : value;
                    heaps[dim].offer(docId, value, priority);
                }
            }
        }

        long postingBytes = 0L;
        PostingList[] lists = new PostingList[dimension];
        for (int d = 0; d < dimension; d++) {
            PrimitivePostings postings = heaps[d].toSortedPostings();
            lists[d] = PostingList.build(postings, documents,
                    config.seismic().blockSize(),
                    config.seismic().summaryComponents(),
                    config.numTables(),
                    config.hashBits());
            postingBytes += lists[d].estimatedBytes();
        }
        this.postingLists = lists;

        long forwardBytes = 0L;
        for (SparseVector v : documents) forwardBytes += v.estimatedBytes();
        this.estimatedBytes = forwardBytes + postingBytes
                + (long) visitedMarks.length * Integer.BYTES;
    }

    @Override
    public List<SearchResult> search(SparseVector query, int k) {
        PriorityQueue<SearchResult> heap = new PriorityQueue<>(
                Comparator.comparingDouble(SearchResult::score)
                        .thenComparingLong(SearchResult::id));
        int mark = nextMark();

        int[] queryDimensions = topQueryDimensions(query);
        for (int i = 0; i < queryDimensions.length; i++) {
            int dimId = queryDimensions[i];
            if (dimId < 0 || dimId >= postingLists.length) continue;
            PostingList pl = postingLists[dimId];
            if (pl.isEmpty()) continue;

            int queryHash = computeHash(query, pl.numBlocks(), config.hashBits());
            pl.searchViaLsh(query, documents, k, queryHash,
                    config.numTables(), heap, visitedMarks, mark);
        }

        ArrayList<SearchResult> results = new ArrayList<>(heap);
        results.sort(Comparator.comparingDouble(SearchResult::score).reversed()
                .thenComparingLong(SearchResult::id));
        return results;
    }

    @Override
    public long estimatedBytes() {
        return estimatedBytes;
    }


    private int computeHash(SparseVector query, int numBlocks, int maxHashBits) {
        int bits = Math.min(maxHashBits, Math.max(1,
                32 - Integer.numberOfLeadingZeros(Math.max(1, numBlocks - 1))));
        int[] dims = query.dimensions();
        float[] vals = query.values();
        float[] dots = new float[bits];
        for (int i = 0; i < dims.length; i++) {
            float val = vals[i];
            int dim = dims[i];
            for (int bit = 0; bit < bits; bit++) {
                dots[bit] += val * hyperplaneValue(0, bit, dim);
            }
        }
        int code = 0;
        for (int bit = 0; bit < bits; bit++) {
            if (dots[bit] >= 0.0f) code |= (1 << bit);
        }
        return code;
    }

    static float hyperplaneValue(int table, int bit, int dim) {
        int h = (table * 1_000_003) ^ (bit * 999_983) ^ (dim * 998_981);
        h ^= h >>> 16;
        h *= 0x45d9f3b;
        h ^= h >>> 16;
        h *= 0xc2b2ae35;
        h ^= h >>> 16;
        return (h & 1) == 0 ? 1.0f : -1.0f;
    }

    private int nextMark() {
        if (currentMark == Integer.MAX_VALUE) {
            visitedMarks = new int[visitedMarks.length];
            currentMark = 1;
        }
        return currentMark++;
    }

    private int[] topQueryDimensions(SparseVector query) {
        int limit = Math.min(config.seismic().queryCut(), query.nnz());
        PriorityQueue<QueryTerm> heap = new PriorityQueue<>(
                Comparator.comparingDouble(QueryTerm::priority));
        int[] dims = query.dimensions();
        float[] vals = query.values();
        for (int i = 0; i < dims.length; i++) {
            float priority = config.seismic().selectByAbsoluteValue()
                    ? Math.abs(vals[i]) : vals[i];
            QueryTerm term = new QueryTerm(dims[i], priority);
            if (heap.size() < limit) heap.add(term);
            else if (priority > heap.peek().priority()) { heap.poll(); heap.add(term); }
        }
        ArrayList<QueryTerm> terms = new ArrayList<>(heap);
        terms.sort(Comparator.comparingDouble(QueryTerm::priority).reversed());
        int[] out = new int[terms.size()];
        for (int i = 0; i < terms.size(); i++) out[i] = terms.get(i).dimension();
        return out;
    }

    private static int inferDimension(List<SparseVector> documents) {
        int max = -1;
        for (SparseVector v : documents) {
            int[] dims = v.dimensions();
            if (dims.length > 0) max = Math.max(max, dims[dims.length - 1]);
        }
        return max + 1;
    }

    private record QueryTerm(int dimension, float priority) {}

    private static final class PostingList {
        private final int[]   docIds;
        private final int[]   blockOffsets;
        private final Summary[] summaries;
        private final int[][][] lshBuckets;
        private final int hashBits;

        private PostingList(int[] docIds, int[] blockOffsets, Summary[] summaries,
                int[][][] lshBuckets, int hashBits) {
            this.docIds = docIds;
            this.blockOffsets = blockOffsets;
            this.summaries = summaries;
            this.lshBuckets = lshBuckets;
            this.hashBits = hashBits;
        }

        static PostingList build(PrimitivePostings postings, List<SparseVector> documents,
                int blockSize, int summaryComponents,
                int numTables, int maxHashBits) {
            int[] docIds = postings.docIds;
            int blockCount = docIds.length == 0 ? 0
                    : (docIds.length + blockSize - 1) / blockSize;
            int[] blockOffsets = new int[blockCount + 1];
            Summary[] summaries = new Summary[blockCount];

            for (int block = 0; block < blockCount; block++) {
                int start = block * blockSize;
                int end = Math.min(start + blockSize, docIds.length);
                blockOffsets[block] = start;
                HashMap<Integer, SummaryValue> values = new HashMap<>();
                for (int i = start; i < end; i++) {
                    SparseVector v = documents.get(docIds[i]);
                    int[] dims = v.dimensions();
                    float[] vv = v.values();
                    for (int j = 0; j < dims.length; j++) {
                        int dim = dims[j];
                        float val = vv[j];
                        values.compute(dim, (ignored, cur) -> {
                            if (cur == null) return new SummaryValue(val, val);
                            cur.add(val);
                            return cur;
                        });
                    }
                }
                summaries[block] = Summary.from(values, summaryComponents);
            }
            blockOffsets[blockCount] = docIds.length;

            int bits = blockCount <= 1 ? 1 : Math.min(maxHashBits,
                    32 - Integer.numberOfLeadingZeros(blockCount - 1));
            int numBuckets = 1 << bits;

            @SuppressWarnings("unchecked")
            ArrayList<Integer>[][] temp = new ArrayList[numTables][numBuckets];
            for (int t = 0; t < numTables; t++)
                for (int b = 0; b < numBuckets; b++)
                    temp[t][b] = new ArrayList<>();

            for (int blk = 0; blk < blockCount; blk++) {
                int[] sDims = summaries[blk].dimensions;
                float[] sVals = summaries[blk].maxValues;
                for (int t = 0; t < numTables; t++) {
                    int code = hashSummary(sDims, sVals, t, bits);
                    temp[t][code].add(blk);
                }
            }

            int[][][] buckets = new int[numTables][numBuckets][];
            for (int t = 0; t < numTables; t++)
                for (int b = 0; b < numBuckets; b++) {
                    ArrayList<Integer> lst = temp[t][b];
                    int[] arr = new int[lst.size()];
                    for (int i = 0; i < arr.length; i++) arr[i] = lst.get(i);
                    buckets[t][b] = arr;
                }

            return new PostingList(docIds, blockOffsets, summaries, buckets, bits);
        }

        boolean isEmpty() {
            return docIds.length == 0;
        }

        int numBlocks()   {
            return summaries.length;
        }

        void searchViaLsh(SparseVector query, List<SparseVector> documents, int k,
                int queryHash, int numTables,
                PriorityQueue<SearchResult> heap, int[] visitedMarks, int mark) {
            boolean[] blockVisited = new boolean[summaries.length];
            int mask = (1 << hashBits) - 1;
            int code = queryHash & mask;

            for (int t = 0; t < numTables; t++) {
                int tableCode = (t == 0) ? code : computeTableHash(query, t, hashBits);
                for (int blockId : lshBuckets[t][tableCode]) {
                    if (blockVisited[blockId]) continue;
                    blockVisited[blockId] = true;
                    scoreBlock(blockId, query, documents, k, heap, visitedMarks, mark);
                }
            }
        }

        private int computeTableHash(SparseVector query, int table, int bits) {
            int[] dims = query.dimensions();
            float[] vals = query.values();
            float[] dots = new float[bits];
            for (int i = 0; i < dims.length; i++) {
                float val = vals[i];
                int dim = dims[i];
                for (int bit = 0; bit < bits; bit++) {
                    dots[bit] += val * LshBlockSeismicKnnIndex.hyperplaneValue(table, bit, dim);
                }
            }
            int code = 0;
            for (int bit = 0; bit < bits; bit++) {
                if (dots[bit] >= 0.0f) code |= (1 << bit);
            }
            return code;
        }

        private static int hashSummary(int[] dims, float[] vals, int table, int bits) {
            float[] dots = new float[bits];
            for (int i = 0; i < dims.length; i++) {
                float val = vals[i];
                int dim = dims[i];
                for (int bit = 0; bit < bits; bit++) {
                    dots[bit] += val * LshBlockSeismicKnnIndex.hyperplaneValue(table, bit, dim);
                }
            }
            int code = 0;
            for (int bit = 0; bit < bits; bit++) {
                if (dots[bit] >= 0.0f) code |= (1 << bit);
            }
            return code;
        }

        private void scoreBlock(int blockId, SparseVector query,
                List<SparseVector> documents, int k,
                PriorityQueue<SearchResult> heap, int[] visitedMarks, int mark) {
            int start = blockOffsets[blockId];
            int end = blockOffsets[blockId + 1];
            for (int i = start; i < end; i++) {
                int docId = docIds[i];
                if (visitedMarks[docId] == mark) continue;
                visitedMarks[docId] = mark;
                SparseVector doc = documents.get(docId);
                float score = query.dot(doc);
                SearchResult result = new SearchResult(doc.id(), score);
                if (heap.size() < k) {
                    heap.add(result);
                } else {
                    SearchResult worst = heap.peek();
                    if (result.score() > worst.score()
                            || (result.score() == worst.score() && result.id() < worst.id())) {
                        heap.poll();
                        heap.add(result);
                    }
                }
            }
        }

        long estimatedBytes() {
            long bytes = (long) docIds.length * Integer.BYTES
                    + (long) blockOffsets.length * Integer.BYTES;
            for (Summary s : summaries) bytes += s.estimatedBytes();
            for (int[][] table : lshBuckets)
                for (int[] bucket : table)
                    bytes += (long) bucket.length * Integer.BYTES;
            return bytes;
        }
    }

    private static final class Summary {
        final int[] dimensions;
        final float[] maxValues;
        final float[] minValues;

        Summary(int[] dimensions, float[] maxValues, float[] minValues) {
            this.dimensions = dimensions;
            this.maxValues  = maxValues;
            this.minValues  = minValues;
        }

        static Summary from(HashMap<Integer, SummaryValue> values, int limit) {
            ArrayList<Map.Entry<Integer, SummaryValue>> entries =
                    new ArrayList<>(values.entrySet());
            entries.sort((a, b) -> Float.compare(
                    b.getValue().priority(), a.getValue().priority()));
            int size = Math.min(limit, entries.size());
            entries = new ArrayList<>(entries.subList(0, size));
            entries.sort(Map.Entry.comparingByKey());
            int[]   dims = new int[size];
            float[] maxV = new float[size];
            float[] minV = new float[size];
            for (int i = 0; i < size; i++) {
                Map.Entry<Integer, SummaryValue> e = entries.get(i);
                dims[i] = e.getKey();
                maxV[i] = e.getValue().max;
                minV[i] = e.getValue().min;
            }
            return new Summary(dims, maxV, minV);
        }

        long estimatedBytes() {
            return (long) dimensions.length * Integer.BYTES
                    + (long) maxValues.length * Float.BYTES
                    + (long) minValues.length * Float.BYTES;
        }
    }

    private static final class SummaryValue {
        float max, min;
        SummaryValue(float max, float min) { this.max = max; this.min = min; }
        void add(float v) { if (v > max) max = v; if (v < min) min = v; }
        float priority() { return Math.max(Math.abs(max), Math.abs(min)); }
    }

    private static final class BoundedPostingHeap {
        private final int[] docIds;
        private final float[] values;
        private final float[] priorities;
        private int size;

        BoundedPostingHeap(int capacity) {
            docIds = new int[capacity];
            values = new float[capacity];
            priorities = new float[capacity];
        }

        void offer(int docId, float value, float priority) {
            if (docIds.length == 0) return;
            if (size < docIds.length) {
                docIds[size] = docId; values[size] = value; priorities[size] = priority;
                siftUp(size++);
            } else if (priority > priorities[0]) {
                docIds[0] = docId; values[0] = value; priorities[0] = priority;
                siftDown(0);
            }
        }

        PrimitivePostings toSortedPostings() {
            int[] od = new int[size];   System.arraycopy(docIds,     0, od, 0, size);
            float[] ov = new float[size]; System.arraycopy(values,     0, ov, 0, size);
            float[] op = new float[size]; System.arraycopy(priorities, 0, op, 0, size);
            PrimitivePostings p = new PrimitivePostings(od, ov, op);
            p.sortDescending();
            return p;
        }

        private void siftUp(int idx) {
            while (idx > 0) {
                int parent = (idx - 1) >>> 1;
                if (priorities[parent] <= priorities[idx]) break;
                swap(parent, idx); idx = parent;
            }
        }

        private void siftDown(int idx) {
            while (true) {
                int l = idx * 2 + 1, r = l + 1, s = idx;
                if (l < size && priorities[l] < priorities[s]) s = l;
                if (r < size && priorities[r] < priorities[s]) s = r;
                if (s == idx) return;
                swap(idx, s); idx = s;
            }
        }

        private void swap(int a, int b) {
            int di = docIds[a]; docIds[a] = docIds[b]; docIds[b] = di;
            float v = values[a]; values[a] = values[b]; values[b] = v;
            float p = priorities[a]; priorities[a] = priorities[b]; priorities[b] = p;
        }
    }

    private static final class PrimitivePostings {
        final int[] docIds;
        @SuppressWarnings("unused")
        final float[] values;
        final float[] priorities;

        PrimitivePostings(int[] docIds, float[] values, float[] priorities) {
            this.docIds = docIds; this.values = values; this.priorities = priorities;
        }

        void sortDescending() { if (docIds.length >= 2) quickSort(0, docIds.length - 1); }

        private void quickSort(int l, int r) {
            int i = l, j = r;
            float pivot = priorities[(l + r) >>> 1];
            while (i <= j) {
                while (priorities[i] > pivot) i++;
                while (priorities[j] < pivot) j--;
                if (i <= j) { swap(i, j); i++; j--; }
            }
            if (l < j) quickSort(l, j);
            if (i < r) quickSort(i, r);
        }

        private void swap(int a, int b) {
            int di = docIds[a]; docIds[a] = docIds[b]; docIds[b] = di;
            float v = values[a]; values[a] = values[b]; values[b] = v;
            float p = priorities[a]; priorities[a] = priorities[b]; priorities[b] = p;
        }
    }
}