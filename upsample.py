import cv2

ori = cv2.imread("test_3.png")
img = cv2.imread("mask_3.png")
print(img.shape)
#up_img = cv2.resize(img, (640,480))
#cv2.imwrite("up_guidance.png", up_img)

full = img + ori
cv2.imwrite("full.jpg", full)