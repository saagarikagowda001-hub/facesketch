#!/usr/bin/env python3
"""
photo_to_sketch.py

Usage:
    python photo_to_sketch.py input.jpg output.png --method a
Methods:
    a - pencil sketch (grayscale -> blur -> dodge blend)
    b - edge + stylized shading (bilateral + adaptive threshold)
"""

import cv2
import numpy as np
import argparse
import os

def dodge_blend(front, back):
    # front and back are uint8 grayscale images
    # result = back / (255 - front) clipped -> creates pencil-dodge effect
    front = front.astype('float32')
    back = back.astype('float32')
    # avoid division by zero
    result = back * 255.0 / (255.0 - front + 1e-6)
    result[result > 255] = 255
    result[front == 255] = 255
    return result.astype('uint8')

def pencil_sketch(img, ksize=21, blur_sigma=0):
    """
    Classic pencil sketch.
    ksize: kernel size for Gaussian blur (odd int)
    blur_sigma: if 0 OpenCV picks from ksize
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Invert grayscale
    inverted = 255 - gray
    # Blur the inverted image
    blurred = cv2.GaussianBlur(inverted, (ksize, ksize), blur_sigma)
    # Dodge blend to get sketch
    sketch = dodge_blend(blurred, gray)
    return sketch

def stylized_sketch(img, d=9, sigmaColor=75, sigmaSpace=75, blockSize=9, C=2):
    """
    Stylized edge sketch:
    - bilateral filter to smooth while preserving edges
    - convert to grayscale and adaptive threshold to get strong edges
    - combine blurred shading and edges
    """
    # Smooth colors but keep edges
    smooth = cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    # Use adaptive threshold to get strong sketch-like edges
    edges = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY,
                                  blockSize if blockSize % 2 == 1 else blockSize+1,
                                  C)
    # Create a subtle shading by downscaling and upscaling + blur (posterize-ish)
    small = cv2.pyrDown(gray)
    small = cv2.pyrUp(small)
    shading = cv2.GaussianBlur(small, (7,7), 0)
    # Combine shading and edges: darken by edges
    combined = cv2.bitwise_and(shading, edges)
    return combined

def parse_args():
    p = argparse.ArgumentParser(description="Convert photo to sketch")
    p.add_argument('input', help='input image path')
    p.add_argument('output', help='output image path')
    p.add_argument('--method', choices=['a','b'], default='a',
                   help='a: pencil dodge (default). b: stylized edge+shading')
    p.add_argument('--ksize', type=int, default=21, help='blur kernel (odd) for method a')
    p.add_argument('--blocksize', type=int, default=9, help='adaptive threshold blocksize for method b')
    return p.parse_args()

def main():
    args = parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    img = cv2.imread(args.input)
    if img is None:
        raise ValueError("Could not read input image (unsupported format or corrupted)")

    if args.method == 'a':
        # ensure kernel is odd and >=3
        k = max(3, args.ksize if args.ksize % 2 == 1 else args.ksize+1)
        out = pencil_sketch(img, ksize=k)
    else:
        bs = max(3, args.blocksize if args.blocksize % 2 == 1 else args.blocksize+1)
        out = stylized_sketch(img, blockSize=bs)

    # If output path expects color, stack channels (optional)
    # cv2.imwrite will infer from array shape.
    success = cv2.imwrite(args.output, out)
    if not success:
        raise IOError("Failed to write output image")
    print(f"Wrote sketch to: {args.output}")

if __name__ == '__main__':
    main()
