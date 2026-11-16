# 漫畫角色畫風轉換工作流

這是 ComfyUI 工作流 V8：自動辨識整頁漫畫中指定角色的多次出場，提供人工修正遮罩的暫停點，使用 SDXL LoRA 逐個轉換人物，再合成回原頁。對話框內偵測到的文字會從原圖還原。

此儲存庫不包含漫畫、遮罩、模型或原始提示詞。工作流中的人物描述、正負面提示詞與 Qwen 編輯指令均已清空；使用前需要自行填寫。原始工作流不受影響。

## 流程

1. 漫畫分割模型偵測人物；Qwen3-VL 根據角色描述判斷目標，臉部偵測與 SAM 協助修正頭部遮罩。
2. 模式 1 產生自動遮罩並暫停。紅色預覽為自動人物遮罩，黃色預覽為對話框文字保護區。
3. 使用 MaskEditor 修正並儲存遮罩；切換模式 2 後執行生成。
4. 完整人物由 SDXL LoRA、Canny ControlNet、臉部／手部 Detailer 及放大模型逐個處理。
5. Qwen Image 2.1 分支用於修整人物接縫與頁邊碎片，最後將結果貼回原頁並還原偵測到的文字區域。

## 需求

- 支援 `TextGenerate`、`TextEncodeQwenImage21` 與 `ComfySwitchNode` 的 ComfyUI 版本。
- 下列第三方節點套件（可透過 ComfyUI Manager 安裝）：
  - [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) 和 [Impact Subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)
  - [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)
  - [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use)
  - [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)
  - [ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger)
  - [Scale Image to Total Pixels Advanced](https://github.com/BigStationW/ComfyUi-Scale-Image-to-Total-Pixels-Advanced)
- 本儲存庫 `custom_nodes` 下的三個資料夾，以及它們需要的 Python 套件：`opencv-python`、`numpy`、`onnxruntime`、`Pillow`、`torch`、`ultralytics`、`segment-anything`。請使用 ComfyUI 自己的 Python 環境管理相依套件。
- 自行取得相容的 SDXL checkpoint、LoRA、SDXL Canny ControlNet、Qwen3-VL 編碼器、Qwen Image 2.1 模型與 VAE、漫畫人物／對話框分割模型、臉部／手部 YOLO、SAM 1、WD14 tagger、RealESRGAN 放大模型及漫畫文字 ONNX 偵測模型。模型不隨本儲存庫提供。

工作流保留了原有的通用模型檔名供辨識，但 SDXL checkpoint 與個人 LoRA 選項已清除，匯入後須依本機安裝情況重新選擇。文字偵測節點預期讀取 `ComfyUI/models/manga_text/manga_text_detector_v0.onnx`；它需要相容於節點實作的模型與輸出格式，不能隨意替換為其他 ONNX 模型。

## 安裝與設定

1. 安裝上列第三方節點與模型，將本儲存庫 `custom_nodes` 內的三個資料夾複製到 ComfyUI 的 `custom_nodes`，然後重新啟動 ComfyUI。
2. 匯入 `workflow/manga_auto_workflow_v8.json`。檢查缺少的節點與模型，選擇 SDXL checkpoint、LoRA、相容的 Canny ControlNet 及其他模型。
3. 自行填寫節點 2 的角色辨識指令；輸出必須是 `YES` 或 `NO`，才能正確篩選。填寫節點 55 的正向提示詞、節點 57 的負向提示詞，以及節點 137、167 的 Qwen 編輯指令。
4. 首次使用前，在 ComfyUI 實際的 input 目錄準備一個名為 `manga_v6_edit_mask.png` 的暫用 PNG，供節點 5 載入。模式 1 會以當前漫畫及遮罩覆寫這個檔案。ComfyUI Desktop 或自訂 `--input-directory` 的位置可能與預設目錄不同。
5. 在節點 1 選擇漫畫，節點 6 選模式 1 並執行。檢查節點 3 和節點 7 的預覽。
6. 節點 5 右鍵開啟 MaskEditor，修正後按 Save；確認節點 5 選中儲存後的 `clipspace-...png`。將節點 6 切為模式 2，再執行生圖。
7. 從 ComfyUI 的 output 目錄下 `manga_auto` 取得結果。

如需建立首次使用的暫用 PNG，可在已安裝 Pillow 的 Python 環境執行以下指令；先將路徑改為 ComfyUI **實際 input 目錄**：

```python
from PIL import Image
Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(r"實際 input 目錄\manga_v6_edit_mask.png")
```

## 限制

- 紅色預覽是自動遮罩，**不顯示手動修改後的結果**；修完後不要再執行模式 1，否則會重新產生自動遮罩。
- 對話框或文字若漏偵測，就可能漏保護；文字框周邊的一部分畫面也可能被保留。對話框邊框與框外音效不保證保留。
- 頁邊碎片會走獨立分支，手動遮罩不一定能修改該分支。小於 64 像素的獨立遮罩區塊會被過濾。
- 角色完全沒有被自動偵測時，流程可能在進入手動修正前報錯；相連的人物遮罩也可能被分配為同一個區域。
- 這是需要自行配置模型與提示詞的工作流範本，並不保證所有漫畫頁、角色或 ComfyUI 版本都能得到相同結果。
