"""
Module contenant une implémentation modulaire de réseaux de neurones
Auteur: Deep Learning Project
"""

import numpy as np
import matplotlib.pyplot as plt


class ActivationFunction:
    """Classe de base pour les fonctions d'activation"""

    @staticmethod
    def sigmoid(x, deriv=False):
        """Fonction sigmoïde et sa dérivée"""
        if deriv:
            return x * (1 - x)
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def relu(x, deriv=False):
        """Fonction ReLU et sa dérivée"""
        if deriv:
            return (x > 0).astype(float)
        return np.maximum(0, x)

    @staticmethod
    def tanh(x, deriv=False):
        """Fonction tanh et sa dérivée"""
        if deriv:
            return 1 - x**2
        return np.tanh(x)


class NeuralNetwork:
    """
    Réseau de neurones multi-couches avec support pour:
    - Architecture personnalisable
    - Dropout
    - Différentes fonctions d'activation
    - Visualisation de l'entraînement
    """

    def __init__(self, layer_sizes, activation='sigmoid', learning_rate=1.0,
                 dropout_rate=0.0, seed=1):
        """
        Initialise le réseau de neurones

        Args:
            layer_sizes: Liste des tailles de couches [input, hidden1, hidden2, ..., output]
            activation: 'sigmoid', 'relu', ou 'tanh'
            learning_rate: Taux d'apprentissage
            dropout_rate: Taux de dropout (0 = pas de dropout)
            seed: Graine aléatoire pour la reproductibilité
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate

        # Sélection de la fonction d'activation
        if activation == 'sigmoid':
            self.activation = ActivationFunction.sigmoid
        elif activation == 'relu':
            self.activation = ActivationFunction.relu
        elif activation == 'tanh':
            self.activation = ActivationFunction.tanh
        else:
            raise ValueError("Activation non supportée")

        # Initialisation des poids
        np.random.seed(seed)
        self.weights = []
        for i in range(self.num_layers - 1):
            # Initialisation de Xavier/Glorot
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            self.weights.append(w)

        # Historique de l'entraînement
        self.training_history = {
            'loss': [],
            'iterations': []
        }

    def forward_propagation(self, X, training=True):
        """
        Propagation avant

        Args:
            X: Données d'entrée
            training: Si True, applique le dropout

        Returns:
            activations: Liste des activations de chaque couche
        """
        activations = [X]
        dropout_masks = []

        for i, w in enumerate(self.weights):
            # Calcul de l'activation
            z = np.dot(activations[-1], w)
            a = self.activation(z)

            # Application du dropout (sauf sur la couche de sortie)
            if training and self.dropout_rate > 0 and i < len(self.weights) - 1:
                mask = np.random.binomial(1, 1 - self.dropout_rate, size=a.shape)
                a = a * mask / (1 - self.dropout_rate)
                dropout_masks.append(mask)

            activations.append(a)

        return activations

    def backward_propagation(self, activations, y):
        """
        Rétropropagation

        Args:
            activations: Liste des activations de forward_propagation
            y: Valeurs cibles

        Returns:
            weight_gradients: Gradients pour chaque poids
        """
        weight_gradients = []

        # Erreur de la couche de sortie
        delta = (y - activations[-1]) * self.activation(activations[-1], deriv=True)

        # Rétropropagation à travers les couches
        for i in range(len(self.weights) - 1, -1, -1):
            # Calcul du gradient
            gradient = np.dot(activations[i].T, delta)
            weight_gradients.insert(0, gradient)

            # Si ce n'est pas la première couche, calculer delta pour la couche précédente
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.activation(activations[i], deriv=True)

        return weight_gradients

    def update_weights(self, weight_gradients):
        """Met à jour les poids avec les gradients"""
        for i in range(len(self.weights)):
            self.weights[i] += self.learning_rate * weight_gradients[i]

    def compute_loss(self, y_true, y_pred):
        """Calcule l'erreur quadratique moyenne"""
        return np.mean(np.square(y_true - y_pred))

    def train(self, X, y, iterations=10000, verbose=True, log_interval=1000):
        """
        Entraîne le réseau de neurones

        Args:
            X: Données d'entrée
            y: Valeurs cibles
            iterations: Nombre d'itérations
            verbose: Afficher les informations d'entraînement
            log_interval: Intervalle pour logger la perte
        """
        if verbose:
            print(f"Début de l'entraînement sur {iterations} itérations...")
            print(f"Architecture: {' -> '.join(map(str, self.layer_sizes))}")
            print(f"Dropout: {self.dropout_rate}, Learning rate: {self.learning_rate}\n")

        for iteration in range(iterations):
            # Forward propagation
            activations = self.forward_propagation(X, training=True)

            # Backward propagation
            weight_gradients = self.backward_propagation(activations, y)

            # Mise à jour des poids
            self.update_weights(weight_gradients)

            # Logging
            if verbose and iteration % log_interval == 0:
                loss = self.compute_loss(y, activations[-1])
                self.training_history['loss'].append(loss)
                self.training_history['iterations'].append(iteration)
                print(f"Iteration {iteration:5d} | Loss: {loss:.6f}")

        # Perte finale
        final_activations = self.forward_propagation(X, training=False)
        final_loss = self.compute_loss(y, final_activations[-1])
        self.training_history['loss'].append(final_loss)
        self.training_history['iterations'].append(iterations)

        if verbose:
            print(f"\nEntraînement terminé!")
            print(f"Perte finale: {final_loss:.6f}")

    def predict(self, X):
        """Fait des prédictions sur de nouvelles données"""
        activations = self.forward_propagation(X, training=False)
        return activations[-1]

    def plot_training_history(self, figsize=(10, 6)):
        """Visualise l'évolution de la perte durant l'entraînement"""
        plt.figure(figsize=figsize)
        plt.plot(self.training_history['iterations'],
                 self.training_history['loss'],
                 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Itérations', fontsize=12)
        plt.ylabel('Perte (MSE)', fontsize=12)
        plt.title('Évolution de la perte durant l\'entraînement', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.yscale('log')  # Échelle logarithmique pour mieux voir la convergence
        plt.tight_layout()
        return plt.gcf()

    def visualize_predictions(self, X, y, figsize=(12, 5)):
        """Visualise les prédictions vs les valeurs réelles"""
        predictions = self.predict(X)

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Graphique 1: Comparaison prédictions vs réalité
        x_range = np.arange(len(y))
        axes[0].bar(x_range - 0.2, y.flatten(), 0.4, label='Valeurs réelles', alpha=0.8, color='green')
        axes[0].bar(x_range + 0.2, predictions.flatten(), 0.4, label='Prédictions', alpha=0.8, color='blue')
        axes[0].set_xlabel('Exemples', fontsize=12)
        axes[0].set_ylabel('Valeur', fontsize=12)
        axes[0].set_title('Prédictions vs Valeurs Réelles', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Graphique 2: Erreurs
        errors = np.abs(y.flatten() - predictions.flatten())
        axes[1].bar(x_range, errors, alpha=0.7, color='red')
        axes[1].set_xlabel('Exemples', fontsize=12)
        axes[1].set_ylabel('Erreur absolue', fontsize=12)
        axes[1].set_title('Erreurs par exemple', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


def create_datasets():
    """Crée différents datasets pour tester les réseaux de neurones"""

    datasets = {}

    # Dataset 1: Simple OR gate
    datasets['OR'] = {
        'X': np.array([[0,0], [0,1], [1,0], [1,1]]),
        'y': np.array([[0], [1], [1], [1]]),
        'description': 'Porte logique OR'
    }

    # Dataset 2: AND gate
    datasets['AND'] = {
        'X': np.array([[0,0], [0,1], [1,0], [1,1]]),
        'y': np.array([[0], [0], [0], [1]]),
        'description': 'Porte logique AND'
    }

    # Dataset 3: XOR gate (non-linéaire)
    datasets['XOR'] = {
        'X': np.array([[0,0], [0,1], [1,0], [1,1]]),
        'y': np.array([[0], [1], [1], [0]]),
        'description': 'Porte logique XOR (nécessite 2+ couches)'
    }

    # Dataset 4: Custom
    datasets['CUSTOM'] = {
        'X': np.array([[0,1,1], [1,1,1], [1,0,0]]),
        'y': np.array([[0], [1], [1]]),
        'description': 'Dataset personnalisé original'
    }

    return datasets


if __name__ == "__main__":
    print("=" * 60)
    print("DÉMO: Réseau de Neurones Modulaire")
    print("=" * 60)

    # Créer les datasets
    datasets = create_datasets()

    # Test 1: Réseau simple pour OR
    print("\n\n--- TEST 1: Porte OR (1 couche cachée) ---")
    data = datasets['OR']
    nn1 = NeuralNetwork([2, 3, 1], learning_rate=0.5)
    nn1.train(data['X'], data['y'], iterations=5000, log_interval=1000)
    print(f"\nPrédictions finales:")
    print(nn1.predict(data['X']))

    # Test 2: Réseau pour XOR
    print("\n\n--- TEST 2: Porte XOR (2 couches cachées) ---")
    data = datasets['XOR']
    nn2 = NeuralNetwork([2, 4, 4, 1], learning_rate=1.0)
    nn2.train(data['X'], data['y'], iterations=10000, log_interval=2000)
    print(f"\nPrédictions finales:")
    print(nn2.predict(data['X']))

    # Test 3: Avec dropout
    print("\n\n--- TEST 3: Avec Dropout (20%) ---")
    nn3 = NeuralNetwork([2, 8, 1], learning_rate=0.5, dropout_rate=0.2)
    nn3.train(data['X'], data['y'], iterations=8000, log_interval=2000)
    print(f"\nPrédictions finales:")
    print(nn3.predict(data['X']))

    print("\n" + "=" * 60)
    print("Module chargé avec succès!")
    print("Utilisez NeuralNetwork pour créer vos propres réseaux.")
    print("=" * 60)
