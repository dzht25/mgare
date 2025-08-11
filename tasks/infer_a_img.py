from mmft import AutoModelForRelationExtraction

pth = r"/home/jhon/projects/mmvre/output/checkpoint-17000"

def infer(imgpath):
    model = AutoModelForRelationExtraction.from_pretrained(pth)
    