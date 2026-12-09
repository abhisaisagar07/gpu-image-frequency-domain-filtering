# GPU Image Frequency-Domain Filtering and Analysis

Capstone project for the GPU Programming Specialization (Course 4,
CUDA Advanced Libraries, Johns Hopkins University, via Coursera).

## What it does

The program loads `data/Lena.png` as a grayscale image and runs a GPU
pipeline built from the libraries taught in this course:

1. **cuFFT** -- the image is transformed to the frequency domain
   (2D forward FFT), a low-pass filter zeroes out frequencies beyond
   radius min(W,H)/8, and the inverse FFT reconstructs the filtered
   image.
2. **Thrust** -- the filtered pixel intensities are sorted on the
   device to obtain min / max / median, and the number of pixels
   brighter than 128 is counted.
3. **cuBLAS** -- the L2 norm (energy) of the original and filtered
   images and their dot product (correlation) are computed with
   `cublasSnrm2` and `cublasSdot`.
4. **NPP** -- a 5x5 box blur of the original image is computed with
   `nppiFilterBox_32f_C1R` and compared against the cuFFT low-pass
   result (mean absolute difference).

All GPU stages are timed with CUDA events, and the results are
printed to stdout and written to `output/results.csv`.

## Outputs

- `output/gray.pgm` -- the input image as grayscale
- `output/filtered.pgm` -- the cuFFT low-pass filtered image
- `output/blurred.pgm` -- the NPP box-blurred image
- `output/results.csv` -- dimensions, timings and statistics
- `output.txt` -- the console summary (created by `run.sh`)

## Build and run

See `INSTALL` for prerequisites. Then:

```
make clean build
./run.sh
```

`run.sh` builds the project, runs it on `data/Lena.png`, and saves
the console summary to `output.txt`.

## Files

- `src/capstone.cu` -- the complete program (single file)
- `data/Lena.png` -- input test image
- `Makefile` -- builds `src/capstone.cu` into `bin/capstone`
- `run.sh` -- build + run + save the console summary
- `INSTALL` -- prerequisites and build/run instructions

## How the GPU is used

The image data lives in device memory for the whole pipeline: the
FFT, the frequency-domain mask, the inverse FFT and the NPP blur all
run on the GPU. Thrust operates on device vectors and cuBLAS on
device pointers; only the final images and the scalar statistics are
copied back to the host.
