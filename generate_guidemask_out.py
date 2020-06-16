import cv2

mask = cv2.imread("guide_mask_bot_full.png")
mask_in = cv2.imread("guide_mask_in.png")

mask_out = mask - mask_in
cv2.imwrite("guide_mask_bot.png", mask_out)