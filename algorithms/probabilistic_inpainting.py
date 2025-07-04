from typing import Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde


def compute_confidence(pixel_coords: np.ndarray, known_coords: np.ndarray, n_neighbors: int) -> np.ndarray:
    """
    Compute confidence scores for a set of pixel coordinates based on their proximity to "known" reference coordinates.
    The confidence for each pixel coordinate is inversely proportional to its average distance to its 'n_neighbors'
    closest known coordinates, adjusted by a 'neighbor_factor' which accounts for the density of known coordinates.

    Parameters
    ----------
    pixel_coords: np.ndarray
        A NumPy array of shape (N, 2), where N is the number of pixel coordinates for which to compute confidence.
    known_coords: np.ndarray
        A NumPy array of shape (M, 2), where M is the number of known reference coordinates.
    n_neighbors: int
        The number of closest 'known_coords' to consider for each 'pixel_coords' when calculating the confidence.
        This value is capped by the total number of 'known_coords' if smaller.

    Returns
    -------
    np.ndarray
        A NumPy array of shape (N,), containing the confidence score for each corresponding 'pixel_coords'.
        Scores range from 0 to 1, where higher values indicate greater confidence (closer to known points).
        Returns an array of zeros if 'known_coords' is empty.
    """
    if known_coords.size == 0:
        return np.zeros(len(pixel_coords))

    # Calculate Euclidean distances from all pixel_coords to all known_coords
    # Shape: (n_pixels, n_known_coords)
    distances = cdist(pixel_coords, known_coords, metric="euclidean")

    # Find the n_neighbors closest pixels for each pixel_coord
    n_closest = min(n_neighbors, known_coords.shape[0])

    # Get indices of closest neighbors for each pixel
    # np.argpartition works along the last axis by default
    closest_indices = np.argpartition(distances, n_closest, axis=1)[:, :n_closest]

    # Get the closest distances using advanced indexing
    # Create row indices for advanced indexing
    row_indices = np.arange(len(pixel_coords))[:, np.newaxis]
    closest_distances = distances[row_indices, closest_indices]

    # Calculate average distance to the closest neighbors for each pixel
    avg_distances = np.mean(closest_distances, axis=1)

    # Calculate neighbor factor (same for all pixels)
    # It compares the number of known pixels with the ideal size of the neighborhood
    neighbor_factor = min(1.0, len(known_coords) / n_neighbors)

    # Confidence scores based on average distances
    confidences = neighbor_factor / (1 + avg_distances)

    return confidences


def get_known_pixels(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identifies and extracts the coordinates and corresponding pixel values of known pixels from an image based on a
    provided mask. A pixel is considered "known" if its value in the mask is 0.

    Parameters
    ----------
    image: np.ndarray
        A NumPy array representing the image, from which pixel values will be extracted. Expected shape: (H, W) where H
        is height and, W is width.
    mask: np.ndarray
        A NumPy array of the same spatial dimensions as `image` (H, W), typically containing integer values (e.g., 0 for
        known, 1 for unknown/masked).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        A tuple containing two NumPy arrays:
        - known_coords: A NumPy array of shape (K, 2), where K is the number of known pixels.
                        Each row represents the (row, column) coordinates of a known pixel.
        - known_values: A NumPy array of shape (K,), containing the pixel values
                        corresponding to `known_coords` from the input `image`.
    """

    # Create a boolean mask where the condition is true
    known_mask = mask == 0

    # Get the coordinates of known pixels
    known_coords = np.argwhere(known_mask)

    # Get the values of known pixels
    known_values = image[known_mask]

    return known_coords, known_values


def estimate_pixel_values(
    pixel_coords: np.ndarray, known_coords: np.ndarray, known_values: np.ndarray, n_neighbors: int, max_intensity: float
) -> np.ndarray:
    """
    Estimates intensity values for a set of 'pixel_coords' based on the values of 'known_coords'. For each pixel to be
    estimated, it finds its 'n_neighbors' closest known pixels. It then attempts to estimate the pixel value using
    Kernel Density Estimation (KDE) on the values of these neighbors. If KDE fails or is not suitable, it falls back
    to a weighted average of the neighbor values, where weights are inversely proportional to distance.

    Parameters
    ----------
    pixel_coords: np.ndarray
        A NumPy array of shape (N, 2), representing the coordinates of the N pixels for which to estimate values.
    known_coords: np.ndarray
        A NumPy array of shape (M, 2), representing the coordinates of the M known pixels.
    known_values: np.ndarray
        A NumPy array of shape (M,), containing the intensity values corresponding to 'known_coords'.
    n_neighbors: int
        The number of closest 'known_coords' to consider for estimating each pixel's value.
        This value is capped by the total number of 'known_coords' if smaller.
    max_intensity: float
        The maximum possible intensity value. Used for clipping estimated values to the valid range
        (e.g., 1.0 for normalized images, 255 for 8-bit images).

    Returns
    -------
    np.ndarray
        A NumPy array of shape (N,), containing the estimated intensity values for each corresponding `pixel_coords`.
        If `known_coords` is empty, returns an array of zeros.
    """

    # Number of pixels for which intensity has to be estimated
    n_pixels = len(pixel_coords)

    # Check if we have at least one pixel with known intensity
    if len(known_coords) == 0:
        return np.zeros(n_pixels)

    # Calculate all pairwise distances at once
    distances = cdist(pixel_coords, known_coords, metric="euclidean")

    # Find closest neighbors for each pixel
    n_closest = min(n_neighbors, len(known_coords))
    closest_indices = np.argsort(distances, axis=1)[:, :n_closest]

    # Get closest values for all pixels at once
    row_indices = np.arange(n_pixels)[:, np.newaxis]
    closest_distances = distances[row_indices, closest_indices]
    closest_values_matrix = known_values[closest_indices]

    # Initialize result array
    estimated_values = np.zeros(n_pixels)

    # Loop over pixel (intensities) to be estimated
    for i in range(n_pixels):
        pixel_closest_values = closest_values_matrix[i]

        # Further check whether there are pixels of known intensities
        if len(pixel_closest_values) == 0:
            estimated_values[i] = 0
            continue

        # Check if all values are the same
        unique_values = np.unique(pixel_closest_values)
        if len(unique_values) == 1:
            estimated_values[i] = unique_values[0]
            continue

        # Try KDE sampling
        try:
            kde = gaussian_kde(pixel_closest_values)
            sampled_value = kde.resample(1)[0, 0]

            if max_intensity <= 1.0:
                sampled_value = np.clip(sampled_value, 0, 1)
            else:
                sampled_value = np.clip(sampled_value, 0, 255)

            estimated_values[i] = sampled_value

        except:
            # Vectorized weighted average fallback
            pixel_distances = closest_distances[i]
            weights = 1.0 / (pixel_distances + 1e-8)
            weights = weights / weights.sum()
            estimated_values[i] = np.average(pixel_closest_values, weights=weights)

    return estimated_values


def confidence_based_inpainting(
    image: np.ndarray,
    mask: np.ndarray,
    n_neighbors: int = 8,
    random_state: Optional[int] = None,
    confidence_threshold: float = 0.1,
) -> np.ndarray:
    """
    Performs image inpainting using a confidence-based approach, where confidence is a measure that prioritizes
    the filling of unknown pixels that have more reliable estimates based on their proximity to known pixels
    and the number of available neighbors. This iterative process fills pixels with the highest confidence first,
    gradually propagating known pixel information into the masked regions.

    Parameters
    ----------
    image: np.ndarray
        The input image as a NumPy array (e.g., grayscale image of shape (H, W)).
    mask: np.ndarray
        A binary mask of the same shape as `image`, where 0 indicates known pixels and 1 indicates unknown (masked)
        pixels that need to be filled.
    n_neighbors: Optional[int]
        The number of closest neighbors to consider for both confidence calculation and pixel value estimation.
        Defaults to 8.
    random_state: Optional[int]
        Seed for the random number generator, used to ensure reproducibility in tie-breaking and KDE sampling.
        Defaults to None (no fixed seed).
    confidence_threshold: Optional[float]
        A threshold used to group candidates with very similar (high) confidence scores. Pixels whose confidence
        is within this threshold of the maximum confidence are filled in the same iteration. Defaults to 0.1.

    Returns
    -------
    np.ndarray
        The inpainted image as a NumPy array, with the masked regions filled.
    """

    # Fix seed
    if random_state is not None:
        np.random.seed(random_state)

    # Create copies of the image and the mask
    result = image.copy()
    mask_copy = mask.copy()

    # Image height, width, and maximum intensity (greyscale images only)
    height, width = image.shape
    max_intensity = image.max()

    # Iteratively fill pixels with highest confidence
    known_coords, known_values = get_known_pixels(image, mask)
    while np.sum(mask_copy) > 0:

        # Find all the indices where mask_copy is 1 (i.e., they need to be filled)
        indices = np.argwhere(mask_copy == 1)

        # Confidences
        confidences = compute_confidence(indices, known_coords, n_neighbors)

        # Vectorized tie-breaker calculation
        tie_breakers = (indices[:, 0] * width + indices[:, 1]) * 1e-10

        # Corrected confidences
        corrected_confidences = confidences - tie_breakers

        # Sort by confidence (highest first)
        candidates = np.stack((corrected_confidences, indices[:, 0], indices[:, 1]), axis=1)
        candidates = candidates[np.argsort(candidates[:, 0])[::-1]]  # Reverse the order for descending

        # Fill the most confident pixel(s)
        max_confidence = candidates[0][0]

        # Find candidates to fill:
        valid_candidates = candidates[np.abs(candidates[:, 0] - max_confidence) < confidence_threshold]
        pixels_to_fill = valid_candidates[:, 1:3].astype(int)

        # Compute estimates
        filtered_pixels = pixels_to_fill[mask_copy[pixels_to_fill[:, 0], pixels_to_fill[:, 1]] == 1]
        estimated_values = estimate_pixel_values(
            filtered_pixels, known_coords, known_values, n_neighbors, max_intensity
        )

        # Save estimates
        result[filtered_pixels[:, 0], filtered_pixels[:, 1]] = estimated_values
        mask_copy[filtered_pixels[:, 0], filtered_pixels[:, 1]] = 0

    return result


def compare_region_with_neighbors(img, mask, neighbor_width=1):
    """
    Compare the average signal of a masked region with its neighboring pixels.

    Parameters:
    -----------
    img : ndarray (n,n)
        Grayscale image
    mask : ndarray (n,n)
        Binary mask where 1s indicate region of interest, 0s are background
    neighbor_width : int
        Width of the neighboring region around the mask (default=1)

    Returns:
    --------
    dict with keys:
        - 'region_mean': Average signal in the masked region
        - 'neighbor_mean': Average signal in neighboring pixels
        - 'difference': region_mean - neighbor_mean
        - 'relative_change': (region_mean - neighbor_mean) / neighbor_mean
        - 'neighbor_mask': Binary mask of the neighboring region
    """

    # Ensure inputs are numpy arrays
    img = np.array(img)
    mask = np.array(mask, dtype=bool)

    # Calculate mean of the masked region
    region_pixels = img[mask]
    region_mean = np.mean(region_pixels)

    # Create dilated mask to find neighbors
    # Use a structuring element to expand the mask
    struct_elem = ndimage.generate_binary_structure(2, 1)  # 4-connectivity
    dilated_mask = mask.copy()

    # Dilate multiple times based on neighbor_width
    for _ in range(neighbor_width):
        dilated_mask = ndimage.binary_dilation(dilated_mask, structure=struct_elem)

    # Neighbor region is dilated area minus original mask
    neighbor_mask = dilated_mask & (~mask)

    # Calculate mean of neighboring pixels
    if np.sum(neighbor_mask) == 0:
        raise ValueError("No neighboring pixels found. The mask might touch image boundaries.")

    neighbor_pixels = img[neighbor_mask]
    neighbor_mean = np.mean(neighbor_pixels)

    # Calculate differences
    difference = region_mean - neighbor_mean
    relative_change = difference / neighbor_mean if neighbor_mean != 0 else np.inf

    return {
        "region_mean": region_mean,
        "neighbor_mean": neighbor_mean,
        "difference": difference,
        "relative_change": relative_change,
        "neighbor_mask": neighbor_mask,
        "region_size": np.sum(mask),
        "neighbor_size": np.sum(neighbor_mask),
    }


def visualize_comparison(result, threshold, verbose=True):
    """
    Simple text-based visualization of the comparison results.
    """
    num_width = 8
    if verbose:
        print(f"Region Analysis:")
        print(f"\tRegion mean:         {result['region_mean']:.3f}")
        print(f"\tRegion size:         {result['region_size']:d} pixels")
        print(f"\tNeighbor mean:       {result['neighbor_mean']:.3f}")
        print(f"\tNeighbor size:       {result['neighbor_size']:d} pixels")
        print(f"\tAbsolute difference: {result['difference']:.3f}")

    if abs(result["relative_change"]) > threshold:
        print(
            f"\tRelative change:     {result['relative_change']:.3f} ({result['relative_change']*100:.1f}%) → Significant change detected!"
        )
    else:
        print(
            f"\tRelative change:     {result['relative_change']:.3f} ({result['relative_change']*100:.1f}%) → No significant change detected."
        )
