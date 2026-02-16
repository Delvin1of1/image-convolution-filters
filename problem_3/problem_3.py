import numpy as np
from PIL import Image
from matplotlib import pyplot as plt


def convolve2D(img, kernel, padding=1, strides=1):
    """
    Perform 2D convolution on a single-channel image.

    Parameters:
        img     : 2D numpy array (single channel)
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

    # Slide the kernel over the image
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
    # Load the baboon image (256x256 RGB)
    img = Image.open('baboon_0_5.jpg')
    npimg = np.array(img, dtype=np.float64)
    h, w, c = npimg.shape
    print(f"Original image shape: {npimg.shape}")
    print(f"Max pixel value: {np.max(npimg)}")

    # Display original image
    plt.figure(1)
    plt.title("Original Image (256x256)")
    plt.imshow(npimg.astype(np.uint8))
    plt.axis('off')

    
    # Create expanded image (512x512) with zeros between pixels
    # Place original pixels at even row/column indices
    large_npimg = np.zeros((2 * h, 2 * w, c))
    large_npimg[0:2*h:2, 0:2*w:2, :] = npimg

    # Display expanded image (before interpolation)
    plt.figure(2)
    plt.title("Expanded Image (zeros inserted)")
    plt.imshow(large_npimg.astype(np.uint8))
    plt.axis('off')

    # Apply Gaussian interpolation filter on each channel
    # Gaussian kernel: h = (1/4) * [[1,2,1],[2,4,2],[1,2,1]]
    gaussian_kernel = (1.0 / 4.0) * np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float64)

    super_npimg = np.zeros((2 * h, 2 * w, c))

    # Apply convolution to each RGB channel independently
    for channel in range(c):
        print(f"Processing channel {channel + 1}/{c}...")
        super_npimg[:, :, channel] = convolve2D(
            large_npimg[:, :, channel],
            gaussian_kernel,
            padding=1,
            strides=1
        )

    # Clip values to valid range [0, 255]
    super_npimg = np.clip(super_npimg, 0, 255)

    # Step 3: Display and save the super-resolution result
    plt.figure(3)
    plt.title("Super-Resolution Image (512x512)")
    plt.imshow(super_npimg.astype(np.uint8))
    plt.axis('off')
    plt.imsave('super_resolution_baboon.png', super_npimg.astype(np.uint8))

    print(f"Super-resolution image shape: {super_npimg.shape}")
    plt.show()
    print("Problem 3 complete. Super-resolution image saved.")


if __name__ == '__main__':
    main()
