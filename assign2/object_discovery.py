
import cv2
import numpy as np
import argparse


def load_image(path):
    img = cv2.imread(path)

    if img is None:
        raise ValueError("Image not found: " + path)

    return img


def segment(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    _, mask = cv2.threshold(
        saturation, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    return mask


def find_objects(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    found = []

    min_area = mask.shape[0] * mask.shape[1] * 0.002

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area < min_area:
            continue

        if w < 30 or h < 30:
            continue

        object_mask = np.zeros(mask.shape, dtype=np.uint8)
        object_mask[labels == i] = 255

        found.append({
            "box": (x, y, w, h),
            "mask": object_mask
        })

    found.sort(key=lambda obj: (obj["box"][1], obj["box"][0]))

    return found


def prepare_object(img, obj):
    x, y, w, h = obj["box"]

    crop = img[y:y+h, x:x+w]
    mask = obj["mask"][y:y+h, x:x+w]

    size = 128

    scale = min(size / w, size / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    crop = cv2.resize(crop, (new_w, new_h))
    mask = cv2.resize(mask, (new_w, new_h))

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    mask_canvas = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = crop
    mask_canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = mask

    canvas[mask_canvas == 0] = 255

    return canvas, mask_canvas


def get_hu(mask):
    moments = cv2.moments(mask)

    hu = cv2.HuMoments(moments).flatten()

    hu = -np.sign(hu) * np.log10(
        np.abs(hu) + 1e-10
    )

    return hu


def get_hog(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog = cv2.HOGDescriptor(
        (128, 128),
        (32, 32),
        (16, 16),
        (16, 16),
        9
    )

    return hog.compute(gray).flatten()


def get_lbp(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    lbp = np.zeros(gray.shape, dtype=np.uint8)

    neighbors = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1)
    ]

    for i, (dy, dx) in enumerate(neighbors):
        shifted = np.roll(
            np.roll(gray, dy, axis=0),
            dx, axis=1
        )

        lbp |= (
            (shifted >= gray).astype(np.uint8) << i
        )

    hist = cv2.calcHist(
        [lbp], [0], mask,
        [256], [0, 256]
    ).flatten()

    hist /= hist.sum() + 1e-10

    return hist


def get_color(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1], mask,
        [30, 32], [0, 180, 0, 256]
    )

    cv2.normalize(
        hist, hist,
        alpha=1,
        norm_type=cv2.NORM_L1
    )

    return hist.flatten()


def extract_features(img, obj):
    crop, mask = prepare_object(img, obj)

    return {
        "hu": get_hu(mask),
        "hog": get_hog(crop),
        "lbp": get_lbp(crop, mask),
        "color": get_color(crop, mask)
    }


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0

    return float(np.dot(a, b) / denominator)


def compare_features(a, b):
    hog_score = cosine_similarity(
        a["hog"], b["hog"]
    )

    lbp_dist = cv2.compareHist(
        a["lbp"].astype(np.float32),
        b["lbp"].astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )

    color_dist = cv2.compareHist(
        a["color"].astype(np.float32),
        b["color"].astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )

    hu_dist = np.mean(
        np.abs(a["hu"] - b["hu"])
    )

    lbp_score = 1 - np.clip(lbp_dist, 0, 1)
    color_score = 1 - np.clip(color_dist, 0, 1)
    hu_score = np.exp(-hu_dist / 3)

    score = (
        0.20 * hog_score +
        0.15 * lbp_score +
        0.50 * color_score +
        0.15 * hu_score
    )

    return float(np.clip(score, 0, 1))


def build_similarity_matrix(features):
    n = len(features)

    matrix = np.eye(n, dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            score = compare_features(
                features[i], features[j]
            )

            matrix[i, j] = score
            matrix[j, i] = score

    return matrix


def cluster_objects(matrix, threshold):
    n = len(matrix)

    groups = [[i] for i in range(n)]

    while True:
        best_pair = None
        best_score = -1

        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                scores = [
                    matrix[a, b]
                    for a in groups[i]
                    for b in groups[j]
                ]

                group_score = float(min(scores))

                if group_score > best_score:
                    best_score = group_score
                    best_pair = (i, j)

        if best_pair is None or best_score < threshold:
            break

        i, j = best_pair

        groups[i].extend(groups[j])
        groups.pop(j)

    return groups


def draw_results(img, objects, groups):
    result = img.copy()

    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 165, 255),
        (255, 0, 255),
        (0, 255, 255),
        (255, 255, 0)
    ]

    for group_id, group in enumerate(groups):
        color = colors[group_id % len(colors)]

        for index in group:
            x, y, w, h = objects[index]["box"]

            cv2.rectangle(
                result,
                (x, y),
                (x+w, y+h),
                color,
                3
            )

            cv2.putText(
                result,
                f"Group {group_id + 1}",
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

    cv2.putText(
        result,
        f"Objects: {len(objects)} | Groups: {len(groups)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", default="fruits.jpg")
    parser.add_argument("--threshold", type=float, default=0.70)

    args = parser.parse_args()

    img = load_image(args.image)

    mask = segment(img)
    objects = find_objects(mask)

    print("\nObjects detected:", len(objects))

    if len(objects) == 0:
        print("No objects detected.")
        return

    features = []

    for obj in objects:
        features.append(
            extract_features(img, obj)
        )

    similarity = build_similarity_matrix(features)

    print("\nPairwise similarity matrix:")
    print(np.round(similarity, 2))

    groups = cluster_objects(
        similarity,
        args.threshold
    )

    print("\nAutomatically discovered groups:")

    for i, group in enumerate(groups):
        scores = [
            similarity[a, b]
            for p, a in enumerate(group)
            for b in group[p+1:]
        ]

        avg_score = np.mean(scores) if scores else 1.0

        print(
            f"Group {i+1}: "
            f"Objects {[x+1 for x in group]} | "
            f"Count: {len(group)} | "
            f"Average similarity: {avg_score:.3f}"
        )

    result = draw_results(img, objects, groups)

    cv2.imwrite("segmentation_mask.jpg", mask)
    cv2.imwrite("matched_output.jpg", result)

    print("\nTotal objects:", len(objects))
    print("Total groups:", len(groups))
    print("Saved: segmentation_mask.jpg")
    print("Saved: matched_output.jpg")

    cv2.imshow("Automatic Object Discovery", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
