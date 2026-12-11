\# Plant Disease Classification



A deep learning project for classifying plant leaf diseases using image classification and a ResNet18-based Convolutional Neural Network (CNN).



\## Project Overview



This project aims to identify plant diseases from leaf images using deep learning techniques. A ResNet18 model was trained to classify images into 38 different plant disease and healthy-leaf categories.



The project includes data exploration, preprocessing, model training, evaluation, and error analysis.



\## Dataset



The dataset contains images belonging to 38 classes of healthy and diseased plant leaves.



\- Number of classes: 38

\- Training, validation, and test datasets

\- Image-based classification task



\## Model Architecture



\- Model: ResNet18

\- Framework: PyTorch

\- Task: Multi-class image classification

\- Number of output classes: 38

\- Training device: CUDA-enabled GPU



The final model was saved as:



`saved\_model/best\_resnet18.pth`



\## Training Configuration



| Parameter | Value |

|---|---|

| Model | ResNet18 |

| Epochs | 15 |

| Batch Size | 8 |

| Number of Classes | 38 |

| Device | CUDA |

| Optimizer | Adam |

| Loss Function | Cross Entropy Loss |



\## Results



The model achieved the following performance on the test dataset:



| Metric | Score |

|---|---:|

| Test Accuracy | 96.94% |

| Macro Precision | 95.30% |

| Macro Recall | 96.84% |

| Macro F1-score | 95.78% |

| Weighted Precision | 97.25% |

| Weighted Recall | 96.94% |

| Weighted F1-score | 96.96% |



The best validation accuracy was \*\*97.29%\*\*, achieved during epoch 14.



\## Error Analysis



A detailed error analysis was performed to identify classes with lower classification performance.



One of the main challenges was distinguishing between:



\- Corn Northern Leaf Blight

\- Corn Cercospora Leaf Spot / Gray Leaf Spot



The model frequently confused these two categories. Visual inspection suggested that similarities in leaf appearance may contribute to this confusion.



This analysis highlights the importance of examining class-level performance in addition to overall accuracy.



\## Project Structure



```text

Plant-Disease-Classification/

│

├── dataset/

│

├── notebooks/

│

├── outputs/

│   ├── sample\_images.png

│   ├── class\_distribution.png

│   ├── training\_curves.png

│   ├── confusion\_matrix.png

│   ├── normalized\_confusion\_matrix.png

│   ├── misclassified\_samples.png

│   └── corn\_northern\_leaf\_blight\_errors.png

│

├── reports/

│   ├── classification\_report.txt

│   ├── class\_error\_analysis.csv

│   └── misclassified\_images.csv

│

├── saved\_model/

│   └── best\_resnet18.pth

│

├── README.md

├── requirements.txt

└── .gitignore

```



\## Visual Results



The `outputs/` directory contains visualizations generated during the project:



\- Sample images from the dataset

\- Class distribution

\- Training and validation curves

\- Confusion matrix

\- Normalized confusion matrix

\- Misclassified image samples

\- Detailed analysis of Corn Northern Leaf Blight classification errors



\## Technologies Used



\- Python

\- PyTorch

\- TorchVision

\- NumPy

\- Pandas

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- Jupyter Notebook



\## How to Run



1\. Clone the repository:



```bash

git https://github.com/zahranaimie/Plant-Disease-Classification

```



2\. Navigate to the project directory:



```bash

cd Plant-Disease-Classification

```



3\. Install the required packages:



```bash

pip install -r requirements.txt

```



4\. Open Jupyter Notebook:



```bash

jupyter notebook

```



5\. Open the notebook in the `notebooks/` directory and run the cells.



Make sure the dataset is placed in the expected directory before running the notebook.



\## Limitations



\- Some visually similar disease categories are difficult to distinguish.

\- Model performance may vary on images captured under different lighting conditions or backgrounds.

\- Further evaluation on images collected outside the training dataset would be useful to assess generalization.



\## Future Improvements



\- Experiment with additional CNN architectures.

\- Apply data augmentation techniques.

\- Investigate methods for improving classification of visually similar disease categories.

\- Evaluate the model on real-world plant images.



\## Author



Developed as a deep learning and computer vision portfolio project.

