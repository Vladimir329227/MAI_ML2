import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    
    # Сортируем по признаку
    sort_indices = np.argsort(feature_vector)
    sorted_features = feature_vector[sort_indices]
    sorted_targets = target_vector[sort_indices]
    
    unique_features = np.unique(sorted_features)
    
    if len(unique_features) <= 1:
        return np.array([]), np.array([]), None, None
    
    # Вычисляем пороги 
    thresholds = (unique_features[:-1] + unique_features[1:]) / 2.0
    
    if len(thresholds) == 0:
        return np.array([]), np.array([]), None, None
    
    n_total = len(target_vector)
    
    # Для векторизации для каждого порога вычисляем количество элементов слева и справа
    comparisons = sorted_features[:, np.newaxis] < thresholds[np.newaxis, :]
    
    n_left = np.sum(comparisons, axis=0)
    n_right = n_total - n_left
    
    valid_mask = (n_left > 0) & (n_right > 0)
    thresholds = thresholds[valid_mask]
    n_left = n_left[valid_mask]
    n_right = n_right[valid_mask]
    comparisons = comparisons[:, valid_mask]
    
    if len(thresholds) == 0:
        return np.array([]), np.array([]), None, None
    
    # Для каждого порога вычисляем количество классов 1 слева и справа
    left_targets = np.sum(sorted_targets[:, np.newaxis] * comparisons, axis=0)
    right_targets = np.sum(sorted_targets) - left_targets
    
    # Вычисляем доли классов
    p1_left = left_targets / n_left
    p0_left = 1 - p1_left
    p1_right = right_targets / n_right
    p0_right = 1 - p1_right
    
    # Вычисляем критерий Джини
    H_left = 1 - p1_left**2 - p0_left**2
    H_right = 1 - p1_right**2 - p0_right**2
    
    p1_total = np.sum(sorted_targets) / n_total
    p0_total = 1 - p1_total
    H_total = 1 - p1_total**2 - p0_total**2
    
    # Information gain
    weighted_H = (n_left / n_total) * H_left + (n_right / n_total) * H_right
    ginis = H_total - weighted_H
    
    # Находим лучший порог 
    best_idx = np.lexsort((thresholds, -ginis))[0]
    
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]
    
    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        # Критерий останова: все объекты в листе относятся к одному классу
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self._min_samples_split is not None and len(sub_y) < self._min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        
        # Перебираем все признаки (начинаем с 0, а не с 1)
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    if current_count > 0:
                        ratio[key] = current_click / current_count
                    else:
                        ratio[key] = 0.0
                
                sorted_categories = sorted(ratio.items(), key=lambda x: x[1])
                categories_map = {cat: idx for idx, (cat, _) in enumerate(sorted_categories)}
                
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            
            if threshold is None or gini is None:
                continue

            split_mask = feature_vector < threshold
            n_left = np.sum(split_mask)
            n_right = len(sub_y) - n_left
            
            if self._min_samples_leaf is not None:
                if n_left < self._min_samples_leaf or n_right < self._min_samples_leaf:
                    continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = split_mask

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [cat for cat, idx in categories_map.items() if idx < threshold]
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        
        feature_idx = node["feature_split"]
        feature_type = self._feature_types[feature_idx]
        
        if feature_type == "real":
            if x[feature_idx] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])
        elif feature_type == "categorical":
            if x[feature_idx] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")

    def get_params(self, deep=True):
        """Получить параметры модели для совместимости с sklearn"""
        return {
            'feature_types': self._feature_types,
            'max_depth': self._max_depth,
            'min_samples_split': self._min_samples_split,
            'min_samples_leaf': self._min_samples_leaf
        }
    
    def set_params(self, **params):
        """Установить параметры модели для совместимости с sklearn"""
        if 'feature_types' in params:
            self._feature_types = params['feature_types']
        if 'max_depth' in params:
            self._max_depth = params['max_depth']
        if 'min_samples_split' in params:
            self._min_samples_split = params['min_samples_split']
        if 'min_samples_leaf' in params:
            self._min_samples_leaf = params['min_samples_leaf']
        return self

    def fit(self, X, y):
        self._tree = {}
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
