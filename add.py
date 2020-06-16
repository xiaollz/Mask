import cv2

img = cv2.imread("input.png")
mask = cv2.imread("mask_seg.png")

masked = (img * (1-mask/255)) + mask
#mask = img + mask

cv2.imwrite("masked.png", masked)