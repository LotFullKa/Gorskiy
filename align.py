import numpy as np
from skimage.transform import rescale

# Read the implementation of the align_image function in pipeline.py
# to see, how these functions will be used for image alignment.

def extract_channel_plates(raw_img, crop):
    h, w = raw_img.shape
    plate_h = h // 3

    b_plate = raw_img[0:plate_h, :]
    g_plate = raw_img[plate_h:2*plate_h, :]
    r_plate = raw_img[2*plate_h:3*plate_h, :]

    plates = [r_plate, g_plate, b_plate]
    coords = [
        np.array([2 * plate_h, 0], dtype=np.int64),
        np.array([plate_h, 0], dtype=np.int64),
        np.array([0, 0], dtype=np.int64)
    ]

    unaligned_rgb = []
    if crop:
        h_border = int(plate_h * 0.1)
        w_border = int(w * 0.1)

        for plate in plates:
            plate = plate[h_border:plate_h - h_border, w_border:w-w_border]
            unaligned_rgb.append(plate)

        coords = list(np.array(coords) + np.array([h_border, w_border]))

    if not unaligned_rgb:
        unaligned_rgb = plates

    return unaligned_rgb, coords

def ncc(img1, img2):
    numerator = np.sum(img1 * img2)
    denominator = np.sqrt(np.sum(img1**2) * np.sum(img2**2))

    return numerator / denominator

def build_pyramid(image, min_size=1200):
    pyramid = [image]
    h, w = image.shape
    current_image = image

    while h > min_size or w > min_size:
        current_image = rescale(
            current_image,
            scale=0.5,
            anti_aliasing=True,
            channel_axis=None
        )
        pyramid.append(image)
        h, w = image.shape

    return pyramid[::-1]


def find_best_shift(img_a, img_b):
    best_metric = 0
    a_to_b = (0, 0)
    h, w = img_a.shape
    search_interval = 15

    for dx in range(-search_interval, search_interval + 1):
        for dy in range(-search_interval, search_interval + 1):
            y1_start, y1_end = max(0, dy), min(h, h + dy)
            x1_start, x1_end = max(0, dx), min(w, w + dx)

            y2_start, y2_end = max(0, -dy), min(h, h - dy)
            x2_start, x2_end = max(0, -dx), min(w, w - dx)

            img1_overlap = img_a[y1_start:y1_end, x1_start:x1_end]
            img2_overlap = img_b[y2_start:y2_end, x2_start:x2_end]

            metric = ncc(img1_overlap, img2_overlap)

            if metric > best_metric:
                best_metric = metric
                a_to_b = (-dy, -dx)

    return np.array(a_to_b)



def find_relative_shift_pyramid(img_a, img_b):
    pyramid1 = build_pyramid(img_a)
    pyramid2 = build_pyramid(img_b)

    total_shift = np.array([0, 0], dtype=np.int64)

    for level in range(len(pyramid1)):
        total_shift *= 2

        current_img1 = pyramid1[level]
        current_img2 = pyramid2[level]

        rolled_img2 = np.roll(current_img2, shift=total_shift, axis=(0, 1))

        local_shift = find_best_shift(current_img1, rolled_img2)

        total_shift += local_shift

    return total_shift


def find_absolute_shifts(
    crops,
    crop_coords,
    find_relative_shift_fn,
):

    r_channel, g_channel, b_channel = crops
    r_coords, g_coords, b_coords = crop_coords

    relative_shift_rg = find_relative_shift_fn(r_channel, g_channel)
    relative_shift_bg = find_relative_shift_fn(b_channel, g_channel)

    geom_shift_r = np.array(r_coords) - np.array(g_coords)
    content_shift_r = np.array(relative_shift_rg)
    absolute_shift_r = content_shift_r - geom_shift_r

    geom_shift_b = np.array(b_coords) - np.array(g_coords)
    content_shift_b = np.array(relative_shift_bg)
    absolute_shift_b =  content_shift_b - geom_shift_b

    return absolute_shift_r, absolute_shift_b


def create_aligned_image(
    channels,
    channel_coords,
    r_to_g,
    b_to_g,
):
    r_crop, g_crop, b_crop = channels
    r_coords, g_coords, b_coords = channel_coords

    relative_shift_r = (r_coords - g_coords) + np.array(r_to_g)
    relative_shift_b = (b_coords - g_coords) + np.array(b_to_g)

    r_aligned = np.roll(r_crop, shift=relative_shift_r, axis=(0, 1))
    b_aligned = np.roll(b_crop, shift=relative_shift_b, axis=(0, 1))

    h, w = g_crop.shape

    dy_r, dx_r = relative_shift_r
    dy_b, dx_b = relative_shift_b

    y_start = int(max(0, dy_r, dy_b))
    x_start = int(max(0, dx_r, dx_b))

    y_end = int(min(h, h + dy_r, h + dy_b))
    x_end = int(min(w, w + dx_r, w + dx_b))

    g_final = g_crop[y_start:y_end, x_start:x_end]
    r_final = r_aligned[y_start:y_end, x_start:x_end]
    b_final = b_aligned[y_start:y_end, x_start:x_end]

    final_image = np.stack([r_final, g_final, b_final], axis=2)

    return final_image


def find_relative_shift_fourier(img_a, img_b):
    fft_a = np.fft.fft2(img_a)
    fft_b = np.fft.fft2(img_b)

    conjugate_fft_a = np.conj(fft_a)
    product = conjugate_fft_a * fft_b

    cross_correlation_matrix = np.fft.ifft2(product)

    peak_coords_flat = np.argmax(cross_correlation_matrix.real)

    dy, dx = np.unravel_index(peak_coords_flat, img_a.shape)

    h, w = img_a.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w

    return np.array([dy, dx])


if __name__ == "__main__":
    import common
    import pipeline

    # Read the source image and the corresponding ground truth information
    test_path = "tests/05_unittest_align_image_pyramid_img_small_input/00"
    raw_img, (r_point, g_point, b_point) = common.read_test_data(test_path)

    # Draw the same point on each channel in the original
    # raw image using the ground truth coordinates
    visualized_img = pipeline.visualize_point(raw_img, r_point, g_point, b_point)
    common.save_image(f"gt_visualized.png", visualized_img)

    for method in ["pyramid", "fourier"]:
        # Run the whole alignment pipeline
        r_to_g, b_to_g, aligned_img = pipeline.align_image(raw_img, method)
        common.save_image(f"{method}_aligned.png", aligned_img)

        # Draw the same point on each channel in the original
        # raw image using the predicted r->g and b->g shifts
        # (Compare with gt_visualized for debugging purposes)
        r_pred = g_point - r_to_g
        b_pred = g_point - b_to_g
        visualized_img = pipeline.visualize_point(raw_img, r_pred, g_point, b_pred)

        r_error = abs(r_pred - r_point)
        b_error = abs(b_pred - b_point)
        print(f"{method}: {r_error = }, {b_error = }")

        common.save_image(f"{method}_visualized.png", visualized_img)
