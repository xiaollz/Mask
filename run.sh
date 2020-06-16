#python test.py --image examples/places2/case1_input.png --mask examples/places2/case1_mask.png --output ../output/case1_output.png --checkpoint_dir ../model_logs

#orig
#python test.py --image ../input/case1_input.png --mask ../input/case1_mask.png --output ../output/case1_output.png --checkpoint_dir ../model_logs

#python test.py --image ../input/14.jpg --mask ../input/14_tf.png --output ../output/14_output.png --checkpoint_dir ../logs/full_model_places2_256_large
#python test.py --image ../input/img_w_00003.jpg --mask ../input/img_w_00003_mask.png --output ../output/img_w_0003_output.png --checkpoint_dir ../logs/full_model_places2_128_large

#Guide
#python test_guide.py --image ../input/14.jpg --mask ../input/14_tf.png --guide ../input/14full_guide.png --output ../output/14_output.png --checkpoint_dir ../model_logs
python test_guide.py --image ../input/img_w_00003.jpg --mask ../input/img_w_00003_mask.png --guide ../input/full_guide_v2.png --output ../output/img_w_0003_guide_output.png --checkpoint_dir ../logs/full_model_places2_256_large
