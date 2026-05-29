package ru.itmo.seismic.lshbuild;

import ru.itmo.seismic.core.KnnIndex;
import ru.itmo.seismic.core.SearchResult;
import ru.itmo.seismic.core.SparseVector;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

public final class LshBuildSeismicKnnIndex implements KnnIndex {

    private final LshBuildConfig config;
    private List<SparseVector> documents = List.of();
    private PostingList[] postingLists = new PostingList[0];
    private int[] visitedMarks = new int[0];
    private int currentMark = 1;
    private long estimatedBytes;

    public LshBuildSeismicKnnIndex(LshBuildConfig config) {
        this.config = config;
    }

    @Override
    public String name() {
        return "lsh-build-seismic";
    }

    @Override
    public void build(List<SparseVector> documents) {
        this.documents = List.copyOf(documents);
        this.visitedMarks = new int[documents.size()];
        int dimension = inferDimension(documents);
        int capacity = Math.min(config.seismic().nPostings(), documents.size());

        BoundedPostingHeap[] heaps = new BoundedPostingHeap[dimension];
        for (int d = 0; d < dimension; d++) {
            heaps[d] = new BoundedPostingHeap(capacity);
        }

        for (int docId = 0; docId < documents.size(); docId++) {
            SparseVector vector = documents.get(docId);
            int[] dims = vector.dimensions();
            float[] values = vector.values();
            for (int i = 0; i < dims.length; i++) {
                int dim = dims[i];
                if (dim >= 0 && dim < dimension) {
                    float value = values[i];
                    float priority = config.seismic().selectByAbsoluteValue()
                            ? Math.abs(value) : value;
                    heaps[dim].offer(docId, value, priority);
                }
            }
        }

        PostingList[] lists = new PostingList[dimension];
        long postingBytes = 0L;
        for (int d = 0; d < dimension; d++) {
            PrimitivePostings postings = heaps[d].toSortedPostings();
            lists[d] = PostingList.buildWithLshGrouping(
                    postings, documents,
                    config.seismic().blockSize(),
                    config.seismic().summaryComponents(),
                    config.lshHashBits());
            postingBytes += lists[d].estimatedBytes();
        }

        long forwardBytes = 0L;
        for (SparseVector document : documents) {
            forwardBytes += document.estimatedBytes();
        }
        this.postingLists = lists;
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
            int dimensionId = queryDimensions[i];
            if (dimensionId < 0 || dimensionId >= postingLists.length) continue;
            PostingList postingList = postingLists[dimensionId];
            if (postingList.isEmpty()) continue;

            postingList.search(
                    query, documents, k,
                    config.seismic().heapFactor(),
                    i == 0 && config.seismic().sortFirstPostingList(),
                    heap, visitedMarks, mark);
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
        float[] values = query.values();
        for (int i = 0; i < dims.length; i++) {
            float priority = config.seismic().selectByAbsoluteValue()
                    ? Math.abs(values[i]) : values[i];
            QueryTerm term = new QueryTerm(dims[i], priority);
            if (heap.size() < limit) {
                heap.add(term);
            } else if (priority > heap.peek().priority()) {
                heap.poll();
                heap.add(term);
            }
        }
        ArrayList<QueryTerm> terms = new ArrayList<>(heap);
        terms.sort(Comparator.comparingDouble(QueryTerm::priority).reversed());
        int[] out = new int[terms.size()];
        for (int i = 0; i < terms.size(); i++) out[i] = terms.get(i).dimension();
        return out;
    }

    private static int inferDimension(List<SparseVector> documents) {
        int max = -1;
        for (SparseVector document : documents) {
            int[] dims = document.dimensions();
            if (dims.length > 0) max = Math.max(max, dims[dims.length - 1]);
        }
        return max + 1;
    }

    static float hyperplaneValue(int bit, int dim) {
        int h = (bit * 999_983) ^ (dim * 998_981);
        h ^= h >>> 16;
        h *= 0x45d9f3b;
        h ^= h >>> 16;
        h *= 0xc2b2ae35;
        h ^= h >>> 16;
        return (h & 1) == 0 ? 1.0f : -1.0f;
    }

    private static int hashDoc(SparseVector doc, int hashBits) {
        int[] dims = doc.dimensions();
        float[] vals = doc.values();
        float[] dots = new float[hashBits];
        for (int i = 0; i < dims.length; i++) {
            float val = vals[i];
            int dim = dims[i];
            for (int bit = 0; bit < hashBits; bit++) {
                dots[bit] += val * hyperplaneValue(bit, dim);
            }
        }
        int code = 0;
        for (int bit = 0; bit < hashBits; bit++) {
            if (dots[bit] >= 0.0f) code |= (1 << bit);
        }
        return code;
    }

    private record QueryTerm(int dimension, float priority) {}

    private static final class PostingList {
        private final int[] docIds;
        private final int[] blockOffsets;
        private final Summary[] summaries;

        private PostingList(int[] docIds, int[] blockOffsets, Summary[] summaries) {
            this.docIds = docIds;
            this.blockOffsets = blockOffsets;
            this.summaries = summaries;
        }

        static PostingList buildWithLshGrouping(
                PrimitivePostings postings,
                List<SparseVector> documents,
                int blockSize,
                int summaryComponents,
                int lshHashBits
        ) {
            int[] srcDocIds = postings.docIds;
            if (srcDocIds.length == 0) {
                return new PostingList(new int[0], new int[]{0}, new Summary[0]);
            }

            int numBuckets = 1 << lshHashBits;

            int[] bucketCount = new int[numBuckets];
            int[] docBucketAssignment = new int[srcDocIds.length];
            for (int i = 0; i < srcDocIds.length; i++) {
                int b = hashDoc(documents.get(srcDocIds[i]), lshHashBits);
                docBucketAssignment[i] = b;
                bucketCount[b]++;
            }

            int[][] bucketDocs = new int[numBuckets][];
            for (int b = 0; b < numBuckets; b++) {
                bucketDocs[b] = new int[bucketCount[b]];
            }
            int[] bucketPos = new int[numBuckets];
            for (int i = 0; i < srcDocIds.length; i++) {
                int b = docBucketAssignment[i];
                bucketDocs[b][bucketPos[b]++] = srcDocIds[i];
            }

            List<int[]> blocks = new ArrayList<>();
            for (int b = 0; b < numBuckets; b++) {
                int[] bDocs = bucketDocs[b];
                if (bDocs.length == 0) continue;
                for (int start = 0; start < bDocs.length; start += blockSize) {
                    int end = Math.min(start + blockSize, bDocs.length);
                    int[] block = new int[end - start];
                    System.arraycopy(bDocs, start, block, 0, block.length);
                    blocks.add(block);
                }
            }

            int[] docIds = new int[srcDocIds.length];
            int[] blockOffsets = new int[blocks.size() + 1];
            Summary[] summaries = new Summary[blocks.size()];

            int offset = 0;
            for (int blk = 0; blk < blocks.size(); blk++) {
                int[] block = blocks.get(blk);
                blockOffsets[blk] = offset;
                System.arraycopy(block, 0, docIds, offset, block.length);

                HashMap<Integer, SummaryValue> values = new HashMap<>();
                for (int docId : block) {
                    SparseVector vector = documents.get(docId);
                    int[] dims = vector.dimensions();
                    float[] vectorValues = vector.values();
                    for (int j = 0; j < dims.length; j++) {
                        int dim = dims[j];
                        float val = vectorValues[j];
                        values.compute(dim, (ignored, current) -> {
                            if (current == null) return new SummaryValue(val, val);
                            current.add(val);
                            return current;
                        });
                    }
                }
                summaries[blk] = Summary.from(values, summaryComponents);
                offset += block.length;
            }
            blockOffsets[blocks.size()] = srcDocIds.length;

            return new PostingList(docIds, blockOffsets, summaries);
        }

        boolean isEmpty() {
            return docIds.length == 0;
        }

        void search(
                SparseVector query,
                List<SparseVector> documents,
                int k,
                float heapFactor,
                boolean sortBlocks,
                PriorityQueue<SearchResult> heap,
                int[] visitedMarks,
                int mark
        ) {
            float[] blockScores = scoreBlocks(query);
            int[] order = blockOrder(blockScores, sortBlocks);

            for (int blockId : order) {
                if (heap.size() == k && blockScores[blockId] < heapFactor * heap.peek().score()) {
                    continue;
                }
                int start = blockOffsets[blockId];
                int end = blockOffsets[blockId + 1];
                for (int i = start; i < end; i++) {
                    int docId = docIds[i];
                    if (visitedMarks[docId] == mark) continue;
                    visitedMarks[docId] = mark;
                    float score = query.dot(documents.get(docId));
                    SearchResult result = new SearchResult(documents.get(docId).id(), score);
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
        }

        private float[] scoreBlocks(SparseVector query) {
            float[] scores = new float[summaries.length];
            for (int i = 0; i < summaries.length; i++) {
                scores[i] = summaries[i].score(query);
            }
            return scores;
        }

        private static int[] blockOrder(float[] scores, boolean sortBlocks) {
            int[] order = new int[scores.length];
            for (int i = 0; i < order.length; i++) order[i] = i;
            if (sortBlocks && order.length > 1) {
                quickSortByScore(order, scores, 0, order.length - 1);
            }
            return order;
        }

        private static void quickSortByScore(int[] order, float[] scores, int left, int right) {
            if (left >= right) return;
            int i = left, j = right;
            float pivot = scores[order[(left + right) >>> 1]];
            while (i <= j) {
                while (scores[order[i]] > pivot) i++;
                while (scores[order[j]] < pivot) j--;
                if (i <= j) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                    i++; j--;
                }
            }
            if (left < j) quickSortByScore(order, scores, left, j);
            if (i < right) quickSortByScore(order, scores, i, right);
        }

        long estimatedBytes() {
            long bytes = (long) docIds.length * Integer.BYTES
                    + (long) blockOffsets.length * Integer.BYTES;
            for (Summary summary : summaries) bytes += summary.estimatedBytes();
            return bytes;
        }
    }

    private static final class Summary {
        private final int[] dimensions;
        private final float[] maxValues;
        private final float[] minValues;

        private Summary(int[] dimensions, float[] maxValues, float[] minValues) {
            this.dimensions = dimensions;
            this.maxValues = maxValues;
            this.minValues = minValues;
        }

        static Summary from(HashMap<Integer, SummaryValue> values, int limit) {
            ArrayList<Map.Entry<Integer, SummaryValue>> entries =
                    new ArrayList<>(values.entrySet());
            entries.sort((a, b) -> Float.compare(
                    b.getValue().priority(), a.getValue().priority()));
            int size = Math.min(limit, entries.size());
            entries = new ArrayList<>(entries.subList(0, size));
            entries.sort(Map.Entry.comparingByKey());

            int[] dimensions = new int[size];
            float[] maxValues = new float[size];
            float[] minValues = new float[size];
            for (int i = 0; i < size; i++) {
                Map.Entry<Integer, SummaryValue> entry = entries.get(i);
                dimensions[i] = entry.getKey();
                maxValues[i] = entry.getValue().max;
                minValues[i] = entry.getValue().min;
            }
            return new Summary(dimensions, maxValues, minValues);
        }

        float score(SparseVector query) {
            int[] queryDimensions = query.dimensions();
            float[] queryValues = query.values();
            int i = 0, j = 0;
            float score = 0.0f;
            while (i < queryDimensions.length && j < dimensions.length) {
                int qd = queryDimensions[i];
                int sd = dimensions[j];
                if (qd == sd) {
                    float qv = queryValues[i];
                    score += qv * (qv >= 0.0f ? maxValues[j] : minValues[j]);
                    i++; j++;
                } else if (qd < sd) {
                    i++;
                } else {
                    j++;
                }
            }
            return score;
        }

        long estimatedBytes() {
            return (long) dimensions.length * Integer.BYTES
                    + (long) maxValues.length * Float.BYTES
                    + (long) minValues.length * Float.BYTES;
        }
    }

    private static final class SummaryValue {
        float max, min;

        SummaryValue(float max, float min) {
            this.max = max;
            this.min = min;
        }

        void add(float value) {
            if (value > max) max = value;
            if (value < min) min = value;
        }

        float priority() {
            return Math.max(Math.abs(max), Math.abs(min));
        }
    }

    private static final class BoundedPostingHeap {
        private final int[] docIds;
        private final float[] values;
        private final float[] priorities;
        private int size;

        BoundedPostingHeap(int capacity) {
            this.docIds = new int[capacity];
            this.values = new float[capacity];
            this.priorities = new float[capacity];
        }

        void offer(int docId, float value, float priority) {
            if (docIds.length == 0) return;
            if (size < docIds.length) {
                docIds[size] = docId;
                values[size] = value;
                priorities[size] = priority;
                siftUp(size++);
            } else if (priority > priorities[0]) {
                docIds[0] = docId;
                values[0] = value;
                priorities[0] = priority;
                siftDown(0);
            }
        }

        PrimitivePostings toSortedPostings() {
            int[] od = new int[size];
            float[] ov = new float[size];
            float[] op = new float[size];
            System.arraycopy(docIds, 0, od, 0, size);
            System.arraycopy(values, 0, ov, 0, size);
            System.arraycopy(priorities, 0, op, 0, size);
            PrimitivePostings p = new PrimitivePostings(od, ov, op);
            p.sortDescending();
            return p;
        }

        private void siftUp(int index) {
            while (index > 0) {
                int parent = (index - 1) >>> 1;
                if (priorities[parent] <= priorities[index]) break;
                swap(parent, index);
                index = parent;
            }
        }

        private void siftDown(int index) {
            while (true) {
                int left = index * 2 + 1, right = left + 1, smallest = index;
                if (left < size && priorities[left] < priorities[smallest]) smallest = left;
                if (right < size && priorities[right] < priorities[smallest]) smallest = right;
                if (smallest == index) return;
                swap(index, smallest);
                index = smallest;
            }
        }

        private void swap(int a, int b) {
            int doc = docIds[a]; docIds[a] = docIds[b]; docIds[b] = doc;
            float val = values[a]; values[a] = values[b]; values[b] = val;
            float pri = priorities[a]; priorities[a] = priorities[b]; priorities[b] = pri;
        }
    }

    private static final class PrimitivePostings {
        final int[] docIds;
        @SuppressWarnings("unused")
        final float[] values;
        final float[] priorities;

        PrimitivePostings(int[] docIds, float[] values, float[] priorities) {
            this.docIds = docIds;
            this.values = values;
            this.priorities = priorities;
        }

        void sortDescending() {
            if (docIds.length >= 2) quickSort(0, docIds.length - 1);
        }

        private void quickSort(int left, int right) {
            int i = left, j = right;
            float pivot = priorities[(left + right) >>> 1];
            while (i <= j) {
                while (priorities[i] > pivot) i++;
                while (priorities[j] < pivot) j--;
                if (i <= j) { swap(i, j); i++; j--; }
            }
            if (left < j) quickSort(left, j);
            if (i < right) quickSort(i, right);
        }

        private void swap(int a, int b) {
            int doc = docIds[a]; docIds[a] = docIds[b]; docIds[b] = doc;
            float val = values[a]; values[a] = values[b]; values[b] = val;
            float pri = priorities[a]; priorities[a] = priorities[b]; priorities[b] = pri;
        }
    }
}