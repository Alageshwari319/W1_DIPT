# WORKSHOP-1-Adding Sunglasses to Your Passport Photo Using OpenCV
## NAME: ALAGESHWARI V
## REG NO: 212224240010

## AIM

To add sunglasses to a passport photo using OpenCV by detecting the eye position, resizing the sunglasses image and blending it with the face image using the alpha channel.

## PROCEDURE

1. Import the required libraries such as OpenCV, NumPy and Matplotlib.

2. Load the face image and sunglasses image using cv2.imread().

3. Identify the left and right eye positions in the face image.

4. Calculate the distance between the eyes and resize the sunglasses according to the eye distance.

5. Separate the colour and alpha channels of the sunglasses image.

6. Create a mask using the alpha channel to blend the sunglasses with the face.

7. Apply arithmetic operations to combine the face region and sunglasses image.

8. Display the original image and the final image with sunglasses using Matplotlib.
   
## CODE
```python
# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Load the Face Image
faceImage = cv2.imread('photo.png')
plt.imshow(faceImage[:,:,::-1]);plt.title("Face")

faceImage.shape
#resized_faceImage.shape
faceImage.shape
# Load the Sunglass image with Alpha channel
# (http://pluspng.com/sunglass-png-1104.html)
glassPNG = cv2.imread('sunglass.png',-1)
plt.imshow(glassPNG[:,:,::-1]);plt.title("glassPNG")
# Crop the empty transparent border around the sunglasses (keeps the lenses round)
glassPNG = glassPNG[280:660, 40:1000]

# Pupil centres measured in 08.JPG (x, y)
leftEye  = np.array([452, 422.])
rightEye = np.array([660, 422.])
eyeMid   = (leftEye + rightEye) / 2
eyeDist  = np.linalg.norm(rightEye - leftEye)

# Lens centres inside the cropped sunglass image (midpoint, distance between lenses)
lensMid, lensDist = np.array([476., 189.]), 517.

# Scale the sunglasses so the lenses sit exactly over the eyes
scale = eyeDist / lensDist
gh0, gw0 = glassPNG.shape[:2]
gw, gh = int(round(gw0 * scale)), int(round(gh0 * scale))   # same aspect ratio, no stretching
glassPNG = cv2.resize(glassPNG, (gw, gh), interpolation=cv2.INTER_AREA)
print("image Dimension ={}".format(glassPNG.shape))

# Top-left corner of the eye region, so lens centres land on the pupils
x1 = int(round(eyeMid[0] - lensMid[0] * scale))
y1 = int(round(eyeMid[1] - lensMid[1] * scale))
x2, y2 = x1 + gw, y1 + gh
print("Eye region: rows {}:{}, cols {}:{}".format(y1, y2, x1, x2))
# Separate the Color and alpha channels
glassBGR = glassPNG[:,:,0:3]
glassMask1 = glassPNG[:,:,3]
# Display the images for clarity
plt.figure(figsize=[15,15])
plt.subplot(121);plt.imshow(glassBGR[:,:,::-1]);plt.title('Sunglass Color channels');
plt.subplot(122);plt.imshow(glassMask1,cmap='gray');plt.title('Sunglass Alpha channel');
# Make a copy
faceWithGlassesNaive = faceImage.copy()

# Replace the eye region with the sunglass image
faceWithGlassesNaive[y1:y2, x1:x2] = glassBGR

plt.imshow(faceWithGlassesNaive[...,::-1])

# Alpha channel as a float in [0,1]. Do NOT use np.uint8(mask/255): that turns every
# semi-transparent pixel (the lenses) into 0 and makes the lenses disappear.
glassMask = cv2.merge((glassMask1, glassMask1, glassMask1)).astype(np.float32) / 255.0

# Make a copy
faceWithGlassesArithmetic = faceImage.copy()

# Get the eye region from the face image
eyeROI = faceWithGlassesArithmetic[y1:y2, x1:x2].astype(np.float32)

# Use the mask to create the masked eye region
maskedEye = cv2.multiply(eyeROI, 1.0 - glassMask)

# Use the mask to create the masked sunglass region
maskedGlass = cv2.multiply(glassBGR.astype(np.float32), glassMask)

# Combine the Sunglass in the Eye Region to get the augmented image
eyeRoiFinal = np.clip(cv2.add(maskedEye, maskedGlass), 0, 255).astype(np.uint8)

# Display the intermediate results
plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(maskedEye.astype(np.uint8)[...,::-1]);plt.title("Masked Eye Region")
plt.subplot(132);plt.imshow(maskedGlass.astype(np.uint8)[...,::-1]);plt.title("Masked Sunglass Region")
plt.subplot(133);plt.imshow(eyeRoiFinal[...,::-1]);plt.title("Augmented Eye and Sunglass")
# Replace the eye ROI with the output from the previous section
faceWithGlassesArithmetic[y1:y2, x1:x2] = eyeRoiFinal

# Display the final result
plt.figure(figsize=[20,20]);
plt.subplot(121);plt.imshow(faceImage[:,:,::-1]); plt.title("Original Image");
plt.subplot(122);plt.imshow(faceWithGlassesArithmetic[:,:,::-1]); plt.title("With Sunglasses");
```

## OUTPUT:

<img width="443" height="578" alt="image" src="https://github.com/user-attachments/assets/a75a9c0a-b39a-4349-9417-1d4100a1197d" />

<img width="687" height="575" alt="image" src="https://github.com/user-attachments/assets/5019c9d3-28a0-4307-9bf5-3313f63ff5d7" />

<img width="1336" height="302" alt="image" src="https://github.com/user-attachments/assets/abc420e9-7650-4884-9fed-a12bc9f23490" />

<img width="445" height="556" alt="image" src="https://github.com/user-attachments/assets/73a08150-3157-4c72-8772-92ecdbbf2b8a" />

<img width="1347" height="232" alt="image" src="https://github.com/user-attachments/assets/37cd6975-979b-4783-9c4d-d35a39555b01" />

<img width="1230" height="761" alt="image" src="https://github.com/user-attachments/assets/96a3d523-b003-4a68-a0bc-30da0a0e0ec4" />

## RESULT:

Thus, sunglasses were successfully added to the passport photo using OpenCV with proper resizing, positioning and alpha blending.


