from paddleocr import PaddleOCR
import sys

if len(sys.argv) < 2:
    print("Usage: python predict.py image_path")
    sys.exit(1)

ocr = PaddleOCR(
    use_angle_cls=True,
    lang='ch',
    rec_model_dir='./',                     # 旧版参数，指向当前目录
    rec_char_dict_path='./ppocr_keys_v1_full.txt',
    show_log=False
)

result = ocr.ocr(sys.argv[1], cls=True)
if result and result[0]:
    text = result[0][0][1][0]
    conf = result[0][0][1][1]
    print(f"Result: {text}")
    print(f"Confidence: {conf:.4f}")
else:
    print("No text recognized")