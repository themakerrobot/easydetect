# The sample pictures

Each is cropped or scaled; `samples.json` holds what the named hub model finds in it.

- `screw.jpg`, `rail.jpg`, `pcb.jpg`, `waste.jpg`: test pictures of Roboflow100-VL (screwdetectclassification,
  defect-detection, deeppcb, recode-waste), Apache-2.0, https://huggingface.co/datasets/probicheaux/rf100-vl
- `inspect/`: test pictures of VisA (Zou et al., ECCV 2022), CC BY 4.0, https://github.com/amazon-science/spot-diff
- `aquarium.jpg`: Aquarium, Roboflow 100, CC BY 4.0, https://huggingface.co/datasets/Francesco/aquarium-qlnqy
- `chess.jpg`: Chess pieces, Roboflow 100, CC BY 4.0, https://huggingface.co/datasets/Francesco/chess-pieces-mjzgj
- `road.jpg`: Vehicles, Roboflow 100, CC BY 4.0, https://huggingface.co/datasets/Francesco/vehicles-q0x2v
- `cat.jpg`: Chelsea, Stéfan van der Walt (scikit-image), CC0, https://scikit-image.org/docs/stable/api/skimage.data.html
- `drawing.jpg`: The Quick, Draw! Dataset, Google, CC BY 4.0, https://github.com/googlecreativelab/quickdraw-dataset

`wall/` holds pictures of the hub's own (`<dataset>/thumb.jpg`): one picture of each dataset with
what its model found drawn on it. Each opens that dataset's page, with its source, licence and credit.
