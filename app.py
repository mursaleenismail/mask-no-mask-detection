



from ultralytics import YOLO
import gradio as gr
from PIL import image



model = YOLO("mask-no-mask-detection-model.pt")

def mask_detection(image):

  predict = model.predict(image)
  result = predict[0].plot()
  return Image.fromarray(result)

  app=gr.Interface(fn=mask_detection,inputs=gr.Image(type="pil"),outputs="image",title="Mask Detection")

  app.launch()

