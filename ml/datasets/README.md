# Dataset setup for AGRIWISE AI

Do not commit downloaded datasets or trained model binaries to the source repository.
Check the source terms before using or redistributing any dataset.

## Disease classification

### Tomato, potato and bell pepper

Recommended source: [PlantVillage on Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage).
Its dataset card declares **CC-BY-SA-3.0**, describes the class labels and provides predefined train/test splits that group images by leaf ID. Cite Mohanty, Hughes and Salathé (2016) when using it. Review the card and attribution/share-alike requirements before distribution.

From the project root, install the Hugging Face download helper if needed and export the three target crops:

```powershell
python -m pip install huggingface-hub
python ml\preprocessing\prepare_plantvillage.py
```

The helper downloads the image archive and the dataset's official color train/test file lists, then writes the selected crops to `ml/datasets/disease/train` and `ml/datasets/disease/validation`. This keeps the original grouped split rather than randomly splitting near-duplicate leaf photos.

### Rice

Recommended starting source: [Paddy Doctor: Paddy Disease Classification on Kaggle](https://www.kaggle.com/competitions/paddy-disease-classification/data). It is a rice-specific labelled image competition. Access requires a Kaggle account. Review and follow the current competition/data terms; do not redistribute competition files unless its terms explicitly allow that.

The expected extracted layout is `ml/datasets/paddy-raw/train.csv` plus one directory per class, with images inside each directory. The helper validates every CSV image reference, creates a reproducible stratified 80/20 image split, prefixes the class names with `Rice___`, and maps `normal` to `healthy`:

```powershell
python ml\preprocessing\prepare_paddy_doctor.py
```

It uses hard links where possible to avoid duplicating the image data; otherwise it copies files and reports that extra disk space is needed. The competition files stay local. The competition has no leaf-group field, so this is a per-image stratified split, not a leaf-grouped split. The helper refuses to overwrite Rice output folders; inspect and remove only those Rice folders before intentionally rerunning it.

### Independent field-image evaluation

Field performance has not yet been measured. Keep a separate, expert-labeled set of real field photos; do not copy images from the training or curated validation folders. Have a qualified agricultural expert confirm each label, and avoid using multiple near-duplicate photos of the same plant across training and evaluation. Do not include personal or location-identifying information in filenames.

Create `ml/datasets/field-validation` with one folder per observed class. Folder names must exactly match entries in `backend/models/class_names.json`; classes without examples may be omitted. Put expert-confirmed photos outside the model's label set in `__out_of_scope__` so false confident predictions are counted rather than silently excluded. Keep these photos and generated reports local; the paths are ignored by git.

From the project root, run:

```powershell
python ml\evaluation\evaluate_disease_model.py --data ml\datasets\field-validation
```

The evaluator uses the model's recorded preprocessing and the same 224x224 OpenCV resize/color path as API inference. It writes `summary.json`, `per_class_metrics.csv`, and `confusion_matrix.csv` under `ml/reports/field-validation`. The report includes top-1 and balanced accuracy, per-class support/precision/recall/F1, class coverage, and the API's 0.60 confidence-threshold coverage and accepted-prediction accuracy. It also reports how often out-of-scope photos pass that threshold. Results are meaningful as field evidence only when labels are independently expert-confirmed and the images are representative.

### Train

After both crop sources are prepared:

```powershell
python ml\training\train_disease_model.py --data ml\datasets\disease --epochs 15
```

The model is not trained until this command completes. Review the printed classification report and confusion matrix; results from field photos may differ from controlled dataset images.

## Crop recommendation

Recommended starting source: [Crop Recommendation Dataset on Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). Its Kaggle metadata declares **Apache-2.0**. It contains N, P, K, temperature, humidity, pH, rainfall and crop labels. The data were assembled for an Indian crop recommendation task; recommendations still need local validation.

Download the CSV from Kaggle and place the file at:

```text
ml/datasets/crop_recommendation.csv
```

Then train and evaluate:

```powershell
python ml\training\train_crop_model.py --csv ml\datasets\crop_recommendation.csv
```

Training saves `backend/models/crop_recommendation.joblib`; the API loads that artifact if present. Without it, the API explicitly reports `rule_based_demo`.
