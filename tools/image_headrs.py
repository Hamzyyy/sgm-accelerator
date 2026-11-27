import cv2
import sys
import os

IMG_W = 320
IMG_H = 96
NUM_FRAMES = 200

left_dir = "/home/hamzy/SGM/Kitti-Data/training/image_2"
right_dir = "/home/hamzy/SGM/Kitti-Data/training/image_3"
disp_dir = "/home/hamzy/SGM/Kitti-Data/training/disp_noc_0"


def write_header(img, array_name, filename):
    with open(filename, "w") as f:
        f.write("#pragma once\n")
        f.write("#include <cstdint>\n\n")

        f.write(
            f"static const uint8_t {array_name}"
            f"[{IMG_H}][{IMG_W}] = {{\n"
        )

        for r in range(IMG_H):
            f.write("    {")

            row_vals = [
                str(int(img[r, c]))
                for c in range(IMG_W)
            ]

            f.write(", ".join(row_vals))
            f.write("}")

            if r != IMG_H - 1:
                f.write(",")

            f.write("\n")

        f.write("};\n")


def write_float_header(img, array_name, filename):
    with open(filename, "w") as f:
        f.write("#pragma once\n")
        f.write("#include <cstdint>\n\n")

        f.write(
            f"static const float {array_name}"
            f"[{IMG_H}][{IMG_W}] = {{\n"
        )

        for r in range(IMG_H):
            f.write("    {")

            row_vals = [
                str(float(img[r, c]))
                for c in range(IMG_W)
            ]

            f.write(", ".join(row_vals))
            f.write("}")

            if r != IMG_H - 1:
                f.write(",")

            f.write("\n")

        f.write("};\n")


def write_scale_header(scale_values, filename):
    with open(filename, "w") as f:
        f.write("#pragma once\n\n")

        f.write(
            f"static const float scale_x_frames"
            f"[{NUM_FRAMES}] = {{\n"
        )

        for i, scale in enumerate(scale_values):
            f.write(f"    {scale}f")

            if i != NUM_FRAMES - 1:
                f.write(",")

            f.write("\n")

        f.write("};\n")


def main():

    scale_x_values = []

    for i in range(NUM_FRAMES):

        file_name = f"{i:06d}_10.png"
        frame_name = f"{i:06d}_10"

        left_header = f"left_{frame_name}.hpp"
        right_header = f"right_{frame_name}.hpp"
        gt_header = f"gt_{frame_name}.hpp"

        left_path = os.path.join(left_dir, file_name)
        right_path = os.path.join(right_dir, file_name)
        gt_path = os.path.join(disp_dir, file_name)

        print(f"Processing frame {i:03d}: {file_name}")

        left = cv2.imread(
            left_path,
            cv2.IMREAD_GRAYSCALE
        )

        right = cv2.imread(
            right_path,
            cv2.IMREAD_GRAYSCALE
        )

        gt = cv2.imread(
            gt_path,
            cv2.IMREAD_UNCHANGED
        )

        if left is None or right is None or gt is None:
            print(
                f"ERROR: Could not read frame {file_name}"
            )
            sys.exit(1)

        # Horizontal disparity scaling factor.
        scale_x = IMG_W / gt.shape[1]
        scale_x_values.append(scale_x)

        # Resize left and right images.
        left = cv2.resize(
            left,
            (IMG_W, IMG_H),
            interpolation=cv2.INTER_AREA
        )

        right = cv2.resize(
            right,
            (IMG_W, IMG_H),
            interpolation=cv2.INTER_AREA
        )

        # KITTI disparity is stored as disparity * 256.
        gt_f = gt.astype("float32") / 256.0

        # Resize GT without interpolating disparity values.
        gt_f = cv2.resize(
            gt_f,
            (IMG_W, IMG_H),
            interpolation=cv2.INTER_NEAREST
        )

        # Scale disparity according to horizontal resizing.
        gt_f = gt_f * scale_x

        write_header(
            left,
            f"left_{frame_name}",
            left_header
        )

        write_header(
            right,
            f"right_{frame_name}",
            right_header
        )

        write_float_header(
            gt_f,
            f"gt_{frame_name}",
            gt_header
        )

    # Generate one scale value for every KITTI frame.
    write_scale_header(
        scale_x_values,
        "scale_x_frames.hpp"
    )

    print()
    print(f"Generated {NUM_FRAMES} frame sets.")
    print("Generated scale_x_frames.hpp")


if __name__ == "__main__":
    main()
