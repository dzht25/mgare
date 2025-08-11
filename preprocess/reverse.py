from PIL import Image
import os
import json

raw = "/home/jhon/data/xfund/zh1/val"
dst = "/home/jhon/data/xfund/zh1"

rawjson = "/home/jhon/data/xfund/zh1/val"
dstjson = "/home/jhon/data/xfund/zh1"
 
#zh_val_0.jpg

for i in range(50):
    imgname = f"zh_val_{i}.jpg"
    imgpath = os.path.join(raw, imgname)

    # 打开图片
    image = Image.open(imgpath)
 
    # 水平翻转图片（实际上是180度旋转）
    flipped_image = image.transpose(Image.FLIP_LEFT_RIGHT)
 
    # 保存翻转后的图片
    newimgpath = os.path.join(dst, imgname)
    flipped_image.save(newimgpath)

with open(rawjson, "r", encoding="utf-8") as f:
    imglabel = json.load(f)
    for i in range(50):
        iwidth = imglabel["documents"][i]["img"]["width"]
        iheight = imglabel["documents"][i]["img"]["height"]
        hc = (iwidth-1) // 2

        for j in range(len(imglabel["documents"][i]["document"])):
            x0 = imglabel["documents"][i]["document"][j]["box"][0]
            x2 = imglabel["documents"][i]["document"][j]["box"][2]
            imglabel["documents"][i]["document"][j]["box"][0] = 2*hc - x0
            imglabel["documents"][i]["document"][j]["box"][2] = 2*hc - x2

            for k in range(len(imglabel["documents"][i]["document"][j]["words"])):
                x00 = imglabel["documents"][i]["document"][j]["words"][k]["box"][0]
                x22 = imglabel["documents"][i]["document"][j]["words"][k]["box"][2]
                imglabel["documents"][i]["document"][j]["words"][k]["box"][0] = 2*hc - x00
                imglabel["documents"][i]["document"][j]["words"][k]["box"][2] = 2*hc - x22

    with open(dstjson, "w", encoding="utf-8") as f1:
        json.dump(imglabel, f1, ensure_ascii=False)
        
        
    print("DONE")