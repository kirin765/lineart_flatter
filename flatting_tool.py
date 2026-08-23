import cv2
import numpy as np
import sys
import os
from skimage.segmentation import watershed
from skimage.measure import label

def process_lineart(input_path, output_path, gap_size=3, threshold=127):
    print(f"Processing {input_path}...")
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error loading {input_path}")
        return

    # Handle images with alpha channel
    if img.shape[2] == 4:
        # Create a white background
        alpha_channel = img[:, :, 3]
        rgb_channels = img[:, :, :3]
        white_background_image = np.ones_like(rgb_channels, dtype=np.uint8) * 255
        alpha_factor = alpha_channel[:, :, np.newaxis] / 255.0
        img = rgb_channels * alpha_factor + white_background_image * (1 - alpha_factor)
        img = img.astype(np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Thresholding to ignore faint grid lines and only keep dark pen lines
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    
    # Dilate lines to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_size, gap_size))
    dilated_lines = cv2.dilate(thresh, kernel, iterations=1)
    
    # Sure background (areas to definitely color)
    sure_bg = cv2.bitwise_not(dilated_lines)
    
    # Label the sure regions
    markers = label(sure_bg)
    
    # Elevation map: distance from the actual drawn lines.
    # Actually, we can use 255 - gray, but to ensure it stops exactly at the thresholded lines
    # and ignores the grid lines in the elevation map as well, we should use the inverted image
    # BUT with the grid lines removed. 
    # Let's create an elevation map where only the dark lines are peaks.
    # We can just use the thresholded image as elevation, but it's binary.
    # To get smooth anti-aliased filling, we can mask the gray image:
    clean_gray = gray.copy()
    clean_gray[gray > threshold] = 255
    elevation_map = 255 - clean_gray
    
    # Run watershed
    labels = watershed(elevation_map, markers)
    
    # Generate flat colors
    colored = np.zeros_like(img)
    num_labels = labels.max()
    
    # Use a fixed seed for reproducible colors, but different for each image if desired
    np.random.seed(42)
    
    # Generate random vibrant colors
    colors = np.random.randint(50, 255, size=(num_labels + 1, 3), dtype=np.uint8)
    
    colored = colors[labels]
    
    cv2.imwrite(output_path, colored)
    print(f"Saved flats to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Lineart Under-coloring (Flatting) Tool")
    parser.add_argument("input", help="Input image path or directory")
    parser.add_argument("output", help="Output image path or directory")
    parser.add_argument("--gap", type=int, default=5, help="Gap size to close (default 5)")
    parser.add_argument("--thresh", type=int, default=127, help="Threshold for line darkness (0-255, default 127). Lower means stricter (ignores faint lines like grids).")
    args = parser.parse_args()
    
    if os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        for filename in os.listdir(args.input):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                in_path = os.path.join(args.input, filename)
                out_path = os.path.join(args.output, filename)
                process_lineart(in_path, out_path, args.gap, args.thresh)
    else:
        process_lineart(args.input, args.output, args.gap, args.thresh)
