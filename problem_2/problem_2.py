from PIL import Image
import numpy as np
from matplotlib import pyplot as plt


def convolve2D(img, kernel, padding=1, strides=1):
    """
    Perform 2D convolution on a grayscale image.

    Parameters:
        img     : 2D numpy array (grayscale image)
        kernel  : 2D numpy array (convolution kernel)
        padding : int, number of zero-padding pixels on each side
        strides : int, step size for the convolution window

    Returns:
        output  : 2D numpy array (convolved image)
    """
    # Flip kernel for true convolution (not cross-correlation)
    kernel = np.flipud(np.fliplr(kernel))

    # Gather shapes
    x_kernshape = kernel.shape[0]
    y_kernshape = kernel.shape[1]
    x_imgshape = img.shape[0]
    y_imgshape = img.shape[1]

    # Compute output dimensions
    x_output = int(((x_imgshape - x_kernshape + 2 * padding) / strides) + 1)
    y_output = int(((y_imgshape - y_kernshape + 2 * padding) / strides) + 1)
    output = np.zeros((x_output, y_output))

    # Apply zero-padding to the image
    if padding != 0:
        imgPadded = np.zeros((x_imgshape + padding * 2, y_imgshape + padding * 2))
        imgPadded[padding:-padding, padding:-padding] = img
    else:
        imgPadded = img

    # Slide the kernel over the image with the given stride
    for y in range(0, y_imgshape, strides):
        for x in range(0, x_imgshape, strides):
            try:
                output[x // strides, y // strides] = (
                    kernel * imgPadded[x : x + x_kernshape, y : y + y_kernshape]
                ).sum()
            except:
                break

    return output


def main():
    # Load the butterfly image as grayscale
    img = Image.open('butterfly.jpg').convert('L')
    npimg = np.array(img, dtype=np.float64)
    print(f"Original image shape: {npimg.shape}")

    # Stride = 3 for all filters in Problem 2
    stride = 3


    # (a) 3x3 Averaging (Low Pass) Filter
    avg_kernel = np.ones((3, 3)) / 9.0
    result_avg = convolve2D(npimg, avg_kernel, padding=1, strides=stride)
    print(f"(a) Output shape with stride={stride}: {result_avg.shape}")
    plt.figure()
    plt.title("(a) 3x3 Averaging Filter (stride=3)")
    plt.imshow(result_avg, cmap='gray')
    plt.axis('off')
    plt.imsave('a_averaging_filter_3x3_stride3.png', result_avg, cmap='gray')

    
    # (b) 3x3 High Pass Filter  (h = identity - average)
    hp_kernel = np.array([
        [-1/9, -1/9, -1/9],
        [-1/9,  8/9, -1/9],
        [-1/9, -1/9, -1/9]
    ])
    result_hp = convolve2D(npimg, hp_kernel, padding=1, strides=stride)
    print(f"(b) Output shape with stride={stride}: {result_hp.shape}")
    plt.figure()
    plt.title("(b) 3x3 High Pass Filter (stride=3)")
    plt.imshow(result_hp, cmap='gray')
    plt.axis('off')
    plt.imsave('b_high_pass_filter_3x3_stride3.png', result_hp, cmap='gray')


    # (c) 3x3 Sharpening Filter with alpha = 0.5
    alpha = 0.5
    sharp_kernel_05 = np.array([
        [-alpha, -alpha,     -alpha],
        [-alpha, 9 - alpha,  -alpha],
        [-alpha, -alpha,     -alpha]
    ]) / 9.0
    result_sharp_05 = convolve2D(npimg, sharp_kernel_05, padding=1, strides=stride)
    print(f"(c) alpha=0.5 Output shape with stride={stride}: {result_sharp_05.shape}")
    plt.figure()
    plt.title("(c) 3x3 Sharpening Filter (α=0.5, stride=3)")
    plt.imshow(result_sharp_05, cmap='gray')
    plt.axis('off')
    plt.imsave('c_sharpening_filter_alpha_0_5_stride3.png', result_sharp_05, cmap='gray')

    
    # (c) 3x3 Sharpening Filter with alpha = 0.3
    alpha = 0.3
    sharp_kernel_03 = np.array([
        [-alpha, -alpha,     -alpha],
        [-alpha, 9 - alpha,  -alpha],
        [-alpha, -alpha,     -alpha]
    ]) / 9.0
    result_sharp_03 = convolve2D(npimg, sharp_kernel_03, padding=1, strides=stride)
    print(f"(c) alpha=0.3 Output shape with stride={stride}: {result_sharp_03.shape}")
    plt.figure()
    plt.title("(c) 3x3 Sharpening Filter (α=0.3, stride=3)")
    plt.imshow(result_sharp_03, cmap='gray')
    plt.axis('off')
    plt.imsave('c_sharpening_filter_alpha_0_3_stride3.png', result_sharp_03, cmap='gray')

    
    # (d) 3x3 Sobel Filter (magnitude of Gx and Gy)
    sobel_x_3 = np.array([
        [ 1,  0, -1],
        [ 2,  0, -2],
        [ 1,  0, -1]
    ], dtype=np.float64)

    sobel_y_3 = np.array([
        [ 1,  2,  1],
        [ 0,  0,  0],
        [-1, -2, -1]
    ], dtype=np.float64)

    result_sobel_x = convolve2D(npimg, sobel_x_3, padding=1, strides=stride)
    result_sobel_y = convolve2D(npimg, sobel_y_3, padding=1, strides=stride)
    result_sobel_3 = np.sqrt(result_sobel_x**2 + result_sobel_y**2)

    print(f"(d) Output shape with stride={stride}: {result_sobel_3.shape}")
    plt.figure()
    plt.title("(d) 3x3 Sobel Filter (stride=3)")
    plt.imshow(result_sobel_3, cmap='gray')
    plt.axis('off')
    plt.imsave('d_sobel_filter_3x3_stride3.png', result_sobel_3, cmap='gray')

    
    # (e) 5x5 Averaging Filter (each element = 1/25)
    avg_kernel_5 = np.ones((5, 5)) / 25.0
    result_avg_5 = convolve2D(npimg, avg_kernel_5, padding=2, strides=stride)
    print(f"(e) Output shape with stride={stride}: {result_avg_5.shape}")
    plt.figure()
    plt.title("(e) 5x5 Averaging Filter (stride=3)")
    plt.imshow(result_avg_5, cmap='gray')
    plt.axis('off')
    plt.imsave('e_averaging_filter_5x5_stride3.png', result_avg_5, cmap='gray')

    
    # (f) 5x5 Sobel Filter (magnitude of Gx and Gy)
    sobel_x_5 = np.array([
        [-1, -2,  0,  2,  1],
        [-2, -3,  0,  3,  2],
        [-3, -4,  0,  4,  3],
        [-2, -3,  0,  3,  2],
        [-1, -2,  0,  2,  1]
    ], dtype=np.float64)

    sobel_y_5 = np.array([
        [ 1,  2,  3,  2,  1],
        [ 2,  3,  4,  3,  2],
        [ 0,  0,  0,  0,  0],
        [-2, -3, -4, -3, -2],
        [-1, -2, -3, -2, -1]
    ], dtype=np.float64)

    result_sobel_x5 = convolve2D(npimg, sobel_x_5, padding=2, strides=stride)
    result_sobel_y5 = convolve2D(npimg, sobel_y_5, padding=2, strides=stride)
    result_sobel_5 = np.sqrt(result_sobel_x5**2 + result_sobel_y5**2)

    print(f"(f) Output shape with stride={stride}: {result_sobel_5.shape}")
    plt.figure()
    plt.title("(f) 5x5 Sobel Filter (stride=3)")
    plt.imshow(result_sobel_5, cmap='gray')
    plt.axis('off')
    plt.imsave('f_sobel_filter_5x5_stride3.png', result_sobel_5, cmap='gray')

    # Show all figures
    plt.show()
    print("Problem 2 complete. All output images saved.")
    print(f"\nKey difference from Problem 1: With stride={stride}, the output images")
    print(f"are approximately 1/{stride} the size of stride=1 outputs, resulting in")
    print("downsampled (smaller) images that lose spatial detail.")


if __name__ == '__main__':
    main()
