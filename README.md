# 🧠 Deep Learning from Scratch

Implémentations de réseaux de neurones artificiels (ANN) en Python/NumPy, sans frameworks.

## 📋 Description

Ce projet contient plusieurs implémentations pédagogiques de réseaux de neurones, allant de simples perceptrons mono-couche à des architectures multi-couches avec dropout. Toutes les implémentations sont faites "from scratch" avec NumPy pour comprendre les mécanismes internes.

## 🚀 Installation

```bash
# Cloner le dépôt
git clone https://github.com/PascalBrouqui/deep_learning.git
cd deep_learning

# Installer les dépendances
pip install -r requirements.txt
```

## 📂 Structure du Projet

```
deep_learning/
├── neural_network.py                      # 🆕 Module principal avec classe NeuralNetwork
├── ann_single_layer_scratchy.py          # Réseau simple 1 couche
├── ann_single_layer_dropout_scratchy.py  # Réseau 1 couche + dropout
├── ann_double_layer_scratchy.py          # Réseau 2 couches (XOR)
├── ann_single_layer_scratchy_ipy.ipynb   # Notebook interactif 1 couche
├── ann_double_layer_scratchy_ipy.ipynb   # Notebook interactif 2 couches
├── demo_complete.ipynb                    # 🆕 Démo complète avec visualisations
├── requirements.txt                       # 🆕 Dépendances Python
└── README.md                             # Ce fichier
```

## 🎯 Fonctionnalités

### Module `neural_network.py` (Nouveau!)

**Architecture Modulaire:**
- ✅ Classes orientées objet
- ✅ Architecture personnalisable (n couches)
- ✅ Multiples fonctions d'activation (sigmoid, ReLU, tanh)
- ✅ Support du dropout
- ✅ Visualisations intégrées

**Exemple d'utilisation:**

```python
from neural_network import NeuralNetwork, create_datasets

# Créer un réseau 2 -> 4 -> 4 -> 1
nn = NeuralNetwork(
    layer_sizes=[2, 4, 4, 1],
    activation='sigmoid',
    learning_rate=1.0,
    dropout_rate=0.2
)

# Charger un dataset (XOR)
datasets = create_datasets()
X = datasets['XOR']['X']
y = datasets['XOR']['y']

# Entraîner
nn.train(X, y, iterations=10000, log_interval=2000)

# Prédire
predictions = nn.predict(X)

# Visualiser
nn.plot_training_history()
nn.visualize_predictions(X, y)
```

### Scripts Originaux

**1. `ann_single_layer_scratchy.py`**
- Réseau de neurones à 1 couche
- Fonction sigmoïde
- Démonstration de base de la rétropropagation

**2. `ann_single_layer_dropout_scratchy.py`**
- Ajout du dropout (20%)
- Prévention du surapprentissage
- Régularisation stochastique

**3. `ann_double_layer_scratchy.py`**
- Architecture à 2 couches cachées (3→4→1)
- Résout le problème XOR (non-linéaire)
- 60,000 itérations d'entraînement

## 📊 Datasets Inclus

Le module `neural_network.py` fournit plusieurs datasets:

| Dataset | Description | Difficulté |
|---------|-------------|-----------|
| **OR** | Porte logique OR | Facile (linéaire) |
| **AND** | Porte logique AND | Facile (linéaire) |
| **XOR** | Porte logique XOR | Difficile (non-linéaire) |
| **CUSTOM** | Dataset original du projet | Moyen |

## 🎓 Démo Interactive

Lancez le notebook `demo_complete.ipynb` pour:
1. Tester différentes architectures
2. Visualiser les courbes d'apprentissage
3. Comparer avec/sans dropout
4. Voir les prédictions en temps réel

```bash
jupyter notebook demo_complete.ipynb
```

## 📈 Exemples de Résultats

### Porte OR (Problème Simple)
```
Iteration     0 | Loss: 0.293066
Iteration  1000 | Loss: 0.004572
Iteration  2000 | Loss: 0.002234
Iteration  5000 | Loss: 0.000869
```

### Porte XOR (Problème Non-Linéaire)
```
Architecture: 2 -> 4 -> 4 -> 1
Iteration     0 | Loss: 0.284726
Iteration  2000 | Loss: 0.092344
Iteration  4000 | Loss: 0.012567
Iteration 10000 | Loss: 0.001234
```

## 🛠️ Exécution

### Scripts Python

```bash
# Réseau simple
python ann_single_layer_scratchy.py

# Avec dropout
python ann_single_layer_dropout_scratchy.py

# Double couche (XOR)
python ann_double_layer_scratchy.py

# Module principal avec démos
python neural_network.py
```

### Notebooks Jupyter

```bash
# Lancer Jupyter
jupyter notebook

# Ouvrir un des notebooks:
# - ann_single_layer_scratchy_ipy.ipynb
# - ann_double_layer_scratchy_ipy.ipynb
# - demo_complete.ipynb (Recommandé!)
```

## 🔬 Concepts Implémentés

- ✅ **Forward Propagation**: Calcul des activations couche par couche
- ✅ **Backward Propagation**: Calcul des gradients via la chaîne dérivée
- ✅ **Gradient Descent**: Mise à jour des poids
- ✅ **Dropout**: Régularisation stochastique
- ✅ **Activation Functions**: Sigmoid, ReLU, Tanh
- ✅ **Loss Function**: Mean Squared Error (MSE)
- ✅ **Weight Initialization**: Xavier/Glorot

## 📚 Prérequis

- Python 3.9+
- NumPy 1.21+
- Matplotlib 3.4+ (pour visualisations)
- Jupyter (optionnel, pour notebooks)

## 🤝 Contributions

Les contributions sont les bienvenues! Pour contribuer:

1. Fork le projet
2. Créer une branche (`git checkout -b feature/amelioration`)
3. Commit vos changements (`git commit -am 'Ajout fonctionnalité'`)
4. Push vers la branche (`git push origin feature/amelioration`)
5. Créer une Pull Request

## 📝 Licence

Ce projet est sous licence Apache 2.0 - voir le fichier [LICENSE](LICENSE) pour plus de détails.

## 👨‍💻 Auteur

**Pascal Brouqui**

## 🎯 Roadmap

### Implémenté ✅
- [x] Réseau simple mono-couche
- [x] Réseau multi-couches
- [x] Dropout
- [x] Visualisations
- [x] Architecture modulaire
- [x] Multiples datasets

### À venir 🚧
- [ ] Optimiseur Adam
- [ ] Batch Normalization
- [ ] Fonction de coût cross-entropy
- [ ] Support pour classification multi-classes
- [ ] Tests sur datasets réels (MNIST, Iris)
- [ ] Export/Import de modèles
- [ ] Tests unitaires

## 📖 Ressources

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen
- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow, Bengio, Courville
- [3Blue1Brown - Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

---

⭐ Si ce projet vous aide, n'hésitez pas à le star!
