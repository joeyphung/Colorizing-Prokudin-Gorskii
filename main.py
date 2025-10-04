import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
import os

# Displays the full image without it going out of the screen size
def display_img(img, opencv=False):
    if opencv:
        b, g, r = cv.split(img)
        img = cv.merge([r, g, b])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray")
    ax.axis("off")

    # Close on key press
    def on_key(_):
        plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

# Converts images that are in uint8 or uint16 to a a consistent np.float64 in the range of [0, 1]
# Also returns whether or not the image is a .tif or a .jpg
def im2double(img):
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0, False
    elif img.dtype == np.uint16:
        return img.astype(np.float64) / 65535.0, True
    else:
        raise TypeError("Image not of type uint8 or uint16.")
    
# Converts images that are in np.float64 in the range of [0, 1] to uint8 in the range of [0, 255] for jpg
def im2uint(img):
    rescaled_img = img * 255.0
    return rescaled_img.astype(np.uint8)

# Crops an image based on the crop value, trimming from all edges of the image by the crop value
def crop_img(img, crop):
    shape = img.shape
    
    len_x = shape[0]
    cropped_x = int(crop * len_x)

    len_y = shape[1]
    cropped_y = int(crop * len_y)
    return img[cropped_x : len_x - cropped_x, cropped_y : len_y - cropped_y]

# Computes the edge strength at each pixel in the image and returns an img based on that
def sobel_img(img):
    grad_x = cv.Sobel(img, cv.CV_64F, 1, 0, ksize=3) # Computes edges in the horizontal direction
    grad_y = cv.Sobel(img, cv.CV_64F, 0, 1, ksize=3) # Computes edges in the vertical direction
    return np.sqrt(grad_x**2 + grad_y**2)

# Returns an aligned version of img1 with img2 based on the measurement_func
# The crop values determines how much of the images are cropped after a shift but before a comparison
# Sobel determines if a sobel filter is applied and then the best displacement is found from that
# Tif determines if an image pyramid will have to be done to find the best displacement
def align(img1, img2, lower_displacement, upper_displacement, crop, measurement_func, sobel, tif):
    # Preprocess the images by possibly applying a sobel edge detector
    adjusted_img1 = img1
    adjusted_img2 = img2
    if sobel:
        adjusted_img1 = sobel_img(img1)
        adjusted_img2 = sobel_img(img2)
    
    # Find the best alignment and return the aligned image as well as the found displacements
    if tif:
        dx, dy = image_pyramid(adjusted_img1, adjusted_img2, crop, lower_displacement, upper_displacement, measurement_func, 5)
    else: 
        dx, dy = image_pyramid(adjusted_img1, adjusted_img2, crop, lower_displacement, upper_displacement, measurement_func, 2)

    aligned_img = np.roll(np.roll(img1, dy, axis=0), dx, axis=1)
    return aligned_img, dx, dy

# Finds the best displacement for img1 to align with img2 within the range of [lower_displacement, upper_displacement] from the starting displacement
# in both the x and y direction
# Utilizes the measurement func to find the best displacement
# Applies a crop after the displacement is done but before a comparison is done
def best_displacement(img1, img2, crop, lower_displacement, upper_displacement, measurement_func, starting_displacement_x=0, starting_displacement_y=0):
    best_score = float('inf')
    cropped_img2 = crop_img(img2, crop)

    # Try shifting the image in the range of [lower_displacement, upper_displacement] in both the horizontal and vertical direction
    for dx in range(lower_displacement + starting_displacement_x, upper_displacement + starting_displacement_x + 1):
        for dy in range(lower_displacement + starting_displacement_y, upper_displacement + starting_displacement_y + 1):
            shifted_img1 = np.roll(np.roll(img1, dy, axis=0), dx, axis=1)
            cropped_img1 = crop_img(shifted_img1, crop)

            score = measurement_func(cropped_img1, cropped_img2)
            if score < best_score:
                best_score = score
                best_shift = (dx, dy)
    
    return best_shift

# Recursively calls itself until it reaches a depth of 0, each calls downsamples the image and returns a displacement found
# The displacement found is used as a starting point to find a better displacement in the upsampled image
def image_pyramid(img1, img2, crop, lower_displacement, upper_displacement, measurement_func, depth):
    if depth == 0:
        dx, dy = best_displacement(img1, img2, crop, lower_displacement, upper_displacement, measurement_func)
        return dx, dy
    
    else:
        # Lower the resolution of the image by a factor of 2 and recursively call the function
        small_img1 = cv.resize(img1, (0,0), fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        small_img2 = cv.resize(img2, (0,0), fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        dx, dy = image_pyramid(small_img1, small_img2, crop, lower_displacement, upper_displacement, measurement_func, depth - 1)

        # Scale up the displacements since these are for the shrunken image
        dx, dy = 2 * dx, 2 * dy
        
        # Do a search for the best displacements on the larger image using the displacements we have found as a starting point
        dx, dy = best_displacement(img1, img2, crop, lower_displacement, upper_displacement, measurement_func, dx, dy)
        return dx, dy

# Calculates the euclidean distance between two images
def euclidean_distance(img1, img2):
    return np.linalg.norm(img1 - img2)

# Calculates the normalized cross correlation between two images
# Since align prioritizes smaller values returned by the measurement func, this has to be negative
def normalized_cross_correlation(img1, img2):
    numererator = np.sum(img1 * img2)
    denominator = np.linalg.norm(img1) * np.linalg.norm(img2)
    return - numererator / denominator

# Converts the grayscale images to a colored image
def convert_img(img_path, lower_displacement=-5, upper_displacement=5, crop=0.05, measurement_func=euclidean_distance, sobel=True):
    # Load the image
    img = cv.imread(img_path, cv.IMREAD_UNCHANGED) # IMREAD_UNCHANGED so that the .tif images aren't converted to uint8
    assert img is not None

    # Convert image pixel values to doubles in the range of [0, 1]   
    img, tif = im2double(img)
        
    # Compute the height of each part (just 1/3 of img.shape[0])
    height = np.floor(img.shape[0] / 3.0).astype(np.uint16)

    # Separate the color channels
    b = img[:height]
    g = img[height: 2*height]
    r = img[2*height: 3*height]

    # Align the green and red images to the blue one
    aligned_g, dx_g, dy_g = align(g, b, lower_displacement, upper_displacement, crop, measurement_func, sobel, tif)
    aligned_r, dx_r, dy_r = align(r, b, lower_displacement, upper_displacement, crop, measurement_func, sobel, tif)

    # Create the colored image by stacking the different channels
    img_to_save = np.dstack([b, aligned_g, aligned_r]) # opencv interprets images as BGR

    # Save the image to the output folder
    name = img_path.split("/")[-1].split(".")[0]
    filename = f"./output/out_{name}.jpg" if sobel else f"./output_no_sobel/out_no_sobel_{name}.jpg"
    img_to_save = im2uint(img_to_save)
    cv.imwrite(filename, img_to_save)

    # Display the image and print the image offsets
    # display_img(img_to_save, opencv=True)
    print(name)
    print(f"Green offset: {dx_g}, {dy_g}")
    print(f"Red offset: {dx_r}, {dy_r}")
    print()

# Applies a function to all of the images in a folder
# A function must be supplied to the convert_folder function 
def convert_folder(folder_path, func):
    assert os.path.isdir(folder_path)

    for filename in os.listdir(folder_path):
        path = folder_path + "/" + filename
        if os.path.isfile(path):
            func(path)

if __name__ == "__main__":
    # Go through all photos in the two folders and convert the files in the folders
    # This converts all of the images in data and my_photos with sobel edge detection on and off
    convert_folder("./data", lambda x: convert_img(x, sobel=True))
    convert_folder("./data", lambda x: convert_img(x, sobel=False))
    convert_folder("./my_photos", lambda x: convert_img(x, sobel=True))
    convert_folder("./my_photos", lambda x: convert_img(x, sobel=False))