package ru.itmo.seismic.core;

import java.util.Arrays;

public final class SparseVector {
    private final long id;
    private final int[] dimensions;
    private final float[] values;
    private final boolean denseSequential;

    public SparseVector(long id, int[] dimensions, float[] values) {
        if (dimensions.length != values.length) {
            throw new IllegalArgumentException("Dimensions and values must have the same length");
        }
        this.id = id;
        this.dimensions = dimensions;
        this.values = values;
        this.denseSequential = isDenseSequential(dimensions);
    }

    public long id() {
        return id;
    }

    public int[] dimensions() {
        return dimensions;
    }

    public float[] values() {
        return values;
    }

    public int nnz() {
        return dimensions.length;
    }

    public float dot(SparseVector other) {
        if (denseSequential && other.denseSequential && values.length == other.values.length) {
            float score = 0.0f;
            for (int i = 0; i < values.length; i++) {
                score += values[i] * other.values[i];
            }
            return score;
        }

        int i = 0;
        int j = 0;
        float score = 0.0f;
        int[] aDim = dimensions;
        int[] bDim = other.dimensions;
        float[] aVal = values;
        float[] bVal = other.values;

        while (i < aDim.length && j < bDim.length) {
            int da = aDim[i];
            int db = bDim[j];
            if (da == db) {
                score += aVal[i] * bVal[j];
                i++;
                j++;
            } else if (da < db) {
                i++;
            } else {
                j++;
            }
        }
        return score;
    }

    private static boolean isDenseSequential(int[] dimensions) {
        for (int i = 0; i < dimensions.length; i++) {
            if (dimensions[i] != i) {
                return false;
            }
        }
        return dimensions.length > 0;
    }

    public long estimatedBytes() {
        return Long.BYTES + (long) dimensions.length * Integer.BYTES + (long) values.length * Float.BYTES;
    }

    public static SparseVector sorted(long id, int[] dimensions, float[] values) {
        Integer[] order = new Integer[dimensions.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Integer.compare(dimensions[a], dimensions[b]));

        int unique = 0;
        int last = Integer.MIN_VALUE;
        for (int idx : order) {
            if (dimensions[idx] != last) {
                unique++;
                last = dimensions[idx];
            }
        }

        int[] sortedDimensions = new int[unique];
        float[] sortedValues = new float[unique];
        int out = -1;
        last = Integer.MIN_VALUE;
        for (int idx : order) {
            int dim = dimensions[idx];
            if (dim != last) {
                out++;
                sortedDimensions[out] = dim;
                sortedValues[out] = values[idx];
                last = dim;
            } else {
                sortedValues[out] += values[idx];
            }
        }
        return new SparseVector(id, sortedDimensions, sortedValues);
    }
}
