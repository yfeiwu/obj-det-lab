/* --------------------------------------------------------------------------
 * 模型动物园：检测站的三个可选模型
 * 每个模型只描述「差异」：权重文件、输入尺寸、补边颜色、归一化方式，
 * 以及展示用的参数 / 精度 / 体积。具体的推理流水线在 detector.js 里按 kind 分派。
 *
 * kind:
 *   yolo  — 单阶段、无锚框（Ultralytics YOLOv8n）：输出 [1,84,8400]，在 JS 里解码
 *   ssd   — 单阶段、锚框（TorchVision SSDLite320）：输出 boxes [N,4] + scores [N,80]
 *   frcnn — 两阶段（TorchVision Faster R-CNN）：RPN → JS 类无关 NMS → RoI 头
 * -------------------------------------------------------------------------- */
export const DET_MODELS = [
  {
    id: 'yolov8n',
    kind: 'yolo',
    name: 'YOLOv8n',
    files: ['model/yolov8n.onnx'],
    input: 640,
    // YOLO 官方 letterbox 用灰 (114,114,114) 补边，像素直接 /255
    pad: [114, 114, 114],
    norm: 'unit',
    params: '3.2M',
    map: '37.3',
    size: '12.8 MB',
    chipKey: 'model.chipYolo',
    tagKey: 'model.tagYolo',
    descKey: 'model.descYolo',
    seenNoteKey: 'dyn.seenNoteYolo',
    pipelineKey: 'yolo',
    statKeys: { raw: 'demo.statRaw', filter: 'demo.statFilter', keep: 'demo.statKeep', keepOff: 'demo.statKeepOff' },
  },
  {
    id: 'ssdlite',
    kind: 'ssd',
    name: 'SSDLite320',
    files: ['model/ssdlite320.onnx'],
    input: 320,
    // TorchVision 预处理：像素归一化后再补 0；等效于先用 ImageNet 均值颜色补边再归一化
    pad: [124, 116, 104],
    norm: 'imagenet',
    params: '3.4M',
    map: '21.3',
    size: '13.8 MB',
    chipKey: 'model.chipSsd',
    tagKey: 'model.tagSsd',
    descKey: 'model.descSsd',
    seenNoteKey: 'dyn.seenNoteSsd',
    pipelineKey: 'ssd',
    statKeys: { raw: 'demo.statAnchor', filter: 'demo.statFilter', keep: 'demo.statKeep', keepOff: 'demo.statKeepOff' },
  },
  {
    id: 'frcnn-mnv3',
    kind: 'frcnn',
    name: 'Faster R-CNN',
    rpn: 'model/frcnn-mnv3-448.rpn.onnx',
    roi: 'model/frcnn-mnv3-448.roi.onnx',
    input: 448,
    pad: [124, 116, 104],
    norm: 'imagenet',
    params: '19.4M',
    map: '32.8',
    size: '20 MB',
    preNmsTop: 2000, // RPN 里先按 objectness 取前 2000 个候选
    postNms: 200, // 类无关 NMS 后送进 RoI 头的区域数
    chipKey: 'model.chipFrcnn',
    tagKey: 'model.tagFrcnn',
    descKey: 'model.descFrcnn',
    seenNoteKey: 'dyn.seenNoteFrcnn',
    pipelineKey: 'frcnn',
    statKeys: { raw: 'demo.statRpn', filter: 'demo.statFilterPairs', keep: 'demo.statKeep', keepOff: 'demo.statKeepOff' },
  },
];

export const DEFAULT_MODEL_ID = DET_MODELS[0].id;

export function getModel(id) {
  return DET_MODELS.find((m) => m.id === id) || DET_MODELS[0];
}
