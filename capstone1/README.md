# Waste Classifier

Capstone 1 project for ML Zoomcamp 2026.

An image classification model that takes a photo of a piece of waste and predicts what material it is: cardboard, glass, metal, paper, plastic or trash (not recyclable). The API also returns which bin the item should go to.

## Problem

Sorting waste correctly is one of the main problems in recycling. When people throw items in the wrong bin, whole batches of recyclable material can end up contaminated and go to the landfill anyway. Recycling plants also spend a lot of time and money sorting things by hand.

A model like this one could be used in two ways:

- In a recycling plant, with a camera over the conveyor belt, to help separate items by material.
- In a mobile app, where a person takes a photo of something and the app tells them which bin it goes to.

The model is trained on photos of single objects on a plain background, so it fits the first use case better. Photos taken with a phone in a messy environment would probably need more training data.

## Dataset

[TrashNet](https://huggingface.co/datasets/garythung/trashnet), created by Gary Thung and Mindy Yang at Stanford (MIT license). I used the resized version (`dataset-resized.zip`, about 43 MB).

It has 2,527 RGB images of 512x384 pixels in 6 classes:

| Class | Images |
|---|---:|
| paper | 594 |
| glass | 501 |
| plastic | 482 |
| metal | 410 |
| cardboard | 403 |
| trash | 137 |

The images are not included in the repository. Download them with:

```bash
./download_data.sh
```

This puts the images in `data/trashnet/<class>/`.

## Exploratory Data Analysis

The full EDA is in [notebooks/notebook.ipynb](notebooks/notebook.ipynb). Main points:

- **Class imbalance:** `trash` has only 137 images (5% of the data), against almost 600 for `paper`. Because of this I used macro F1 as the main metric, not only accuracy.
- **Image format:** all images are 512x384 and RGB, so no cleaning was needed there.
- **Duplicates with conflicting labels:** I found 3 pairs of identical files (same MD5 hash) where each copy has a different label: one is in both `glass` and `metal`, and two are in both `glass` and `plastic`. Since there is no way to know the correct label, I removed the 6 images. 2,521 images were left.
- **Color:** cardboard is the darkest class on average and the most brown. The averages of the other classes are close to each other (glass and plastic have almost the same brightness), so the model needs shape and texture to separate them.
- **Photo conditions:** every photo shows one object on a white background, taken from above. This makes the task easier but limits how well the model works on other kinds of photos.

## Model Training

The data was split into train, validation and test (60/20/20), stratified by class.

I used transfer learning with 3 CNNs pretrained on ImageNet: MobileNetV3 Large, ResNet18 and EfficientNet-B0. Each backbone was frozen and used as a feature extractor, and two kinds of classifiers were trained on top of the features: logistic regression and a small neural network head.

| Backbone | Classifier | Val accuracy | Val macro F1 |
|---|---|---:|---:|
| MobileNetV3 Large | NN head | 0.909 | 0.881 |
| EfficientNet-B0 | NN head | 0.903 | 0.875 |
| EfficientNet-B0 | Logistic regression | 0.897 | 0.875 |
| MobileNetV3 Large | Logistic regression | 0.897 | 0.868 |
| ResNet18 | NN head | 0.867 | 0.844 |
| ResNet18 | Logistic regression | 0.859 | 0.818 |

MobileNetV3 with the NN head was the best, although the difference with EfficientNet-B0 is small. Both are light models (about 5.5 and 5.3 million parameters), against 11.7 million for ResNet18.

### Tuning

With MobileNetV3 I tuned the head in this order: learning rate, size of the inner dense layer, and dropout. Each configuration was trained with 3 seeds and the results were averaged, because the validation set is small and one run is noisy.

The best configuration was learning rate 0.003, an inner layer of 512 units, dropout 0.5 and 12 epochs. It got 0.921 validation accuracy and 0.901 macro F1.

### Augmentation and fine-tuning

I also tried training the whole network end to end with data augmentation (random crops, flips, rotations and color changes), and then unfreezing the backbone to fine-tune it with a small learning rate.

| Approach | Val accuracy | Val macro F1 |
|---|---:|---:|
| Logistic regression on features | 0.897 | 0.868 |
| Tuned head on features | 0.921 | 0.901 |
| Frozen backbone + augmentation | 0.895 | 0.866 |
| Augmentation + fine-tuning | 0.911 | 0.893 |

Neither of them beat the simple tuned head, and they take longer to train because every image goes through the network in every epoch. I think the dataset is too small to retrain the whole network, and the ImageNet features already work well for these photos. So the final model is the frozen MobileNetV3 with the tuned head.

## Test Results

The final model was trained on train + validation and evaluated on the test set (505 images). I had also evaluated an earlier version on a test split before removing the duplicates and repeating the tuning. The final configuration was chosen using only the validation scores.

| Metric | Score |
|---|---:|
| Accuracy | 0.899 |
| Macro F1 | 0.890 |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| cardboard | 0.987 | 0.938 | 0.962 |
| glass | 0.874 | 0.900 | 0.887 |
| metal | 0.864 | 0.854 | 0.859 |
| paper | 0.891 | 0.958 | 0.923 |
| plastic | 0.902 | 0.865 | 0.883 |
| trash | 0.875 | 0.778 | 0.824 |

About half of the errors (26 of 51) are confusions between glass, metal and plastic, which can look similar in the photos (shiny surfaces, similar colors). `trash` has the lowest recall, which makes sense because it is the smallest class and the items in it are very different from each other.

## Deployment

The PyTorch model is exported to ONNX, and the API runs it with `onnxruntime`. This way the Docker image doesn't need PyTorch, so it is much smaller. The notebook checks that the ONNX model gives the same predictions as the PyTorch one on the whole test set.

The API is built with FastAPI:

- `GET /health`: health check.
- `POST /predict`: receives an image file and returns the predicted class, its probability, the bin it goes to and the probabilities for all classes.

Example response:

```json
{
  "class": "glass",
  "probability": 1.0,
  "bin": "glass",
  "probabilities": {
    "cardboard": 0.0,
    "glass": 1.0,
    "metal": 0.0,
    "paper": 0.0,
    "plastic": 0.0,
    "trash": 0.0
  }
}
```

Interactive documentation is available at `/docs`, where you can upload an image from the browser.

## Run locally

You need [uv](https://docs.astral.sh/uv/) installed. Clone the repository and go to the project folder:

```bash
cd capstone1
```

Install the dependencies (this creates a virtual environment in `.venv`):

```bash
uv sync
```

Download the dataset:

```bash
./download_data.sh
```

Train the model. This downloads the pretrained MobileNetV3 weights the first time, extracts the features and saves `models/waste_classifier.onnx` and `models/model_metadata.json`. It takes about a minute.

```bash
uv run python train.py
```

The trained model is already in the repository, so this step is optional if you only want to run the API.

Predict a single image from the command line:

```bash
uv run python predict.py images/sample_glass.jpg
```

Start the API:

```bash
uv run uvicorn app:app --port 8000
```

In another terminal, send a test image:

```bash
uv run python test.py images/sample_plastic.jpg
```

Or with curl:

```bash
curl -X POST -F "file=@images/sample_cardboard.jpg" http://localhost:8000/predict
```

## Run with Docker

The image only installs the serving dependencies (FastAPI, onnxruntime, Pillow, numpy).

Build the image:

```bash
docker build -t waste-classifier:v1 .
```

Run the container:

```bash
docker run --rm -p 8000:8000 waste-classifier:v1
```

Test it:

```bash
uv run python test.py images/sample_glass.jpg
```

## Run on Kubernetes (kind)

The manifests are in `kube-config/`: a deployment, a service and a horizontal pod autoscaler.

To do all the basic steps at once (build, cluster, deploy and port forward) run `./run_kind.sh`. When it is ready, the API is at `http://localhost:8080/docs`. The same steps by hand are:

Create a local cluster and load the image:

```bash
kind create cluster --name waste
```

```bash
kind load docker-image waste-classifier:v1 --name waste
```

Deploy:

```bash
kubectl apply -f kube-config/deployment.yaml
```

```bash
kubectl apply -f kube-config/service.yaml
```

Check that the pod is running:

```bash
kubectl get pods
```

Forward the service port and test it:

```bash
kubectl port-forward service/waste-classifier 8080:80
```

```bash
uv run python test.py images/sample_glass.jpg http://localhost:8080
```

The autoscaler needs the metrics server installed in the cluster:

```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
```

```bash
kubectl patch deployment metrics-server -n kube-system --type='json' -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

```bash
kubectl apply -f kube-config/hpa.yaml
```

This is the response of the API running on the kind cluster, for `images/sample_glass.jpg`:

![Response of the API running on kind](images/api_demo.png)

### Load test

I tested the autoscaler with 4 clients sending images at the same time for 55 seconds. The first version answered only 249 requests and the pod stopped passing the health checks. The reason was that onnxruntime opened one thread per core of the machine, but the pod is limited to 1 CPU. After setting it to one thread (and making the endpoint not block `/health`), the service answered 3,728 requests with no errors and the autoscaler went from 1 to 3 pods.

Delete the cluster when you are done:

```bash
kind delete cluster --name waste
```

## Project Structure

```text
capstone1/
├── data/                  # images go here (download_data.sh)
├── images/                # sample images from the test set and API screenshot
├── kube-config/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── hpa.yaml
├── models/
│   ├── waste_classifier.onnx
│   └── model_metadata.json
├── notebooks/
│   └── notebook.ipynb     # EDA, model selection, tuning
├── app.py                 # FastAPI app
├── predict.py             # loads the ONNX model and makes predictions
├── train.py               # trains the final model and exports it
├── test.py                # sends an image to the API
├── download_data.sh
├── run_kind.sh           # deploys the API to a local kind cluster
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Limitations

- All the photos were taken in the same conditions (white background, one object, good light). The model will likely do worse with real photos.
- The dataset is small, especially the `trash` class.
- Some labels in the original dataset are wrong (the duplicates found in the EDA), so there may be more mislabeled images that are harder to detect.

## Technologies

Python, PyTorch, torchvision, scikit-learn, ONNX, onnxruntime, FastAPI, Docker, Kubernetes (kind) and uv.
