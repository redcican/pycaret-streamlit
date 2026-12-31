import Foundation

public typealias Params = [String: Double]

/// One tunable hyperparameter.
public struct ParamSpec: Sendable, Identifiable, Hashable {
    public let id: String
    public let label: String
    public let range: ClosedRange<Double>
    public let isLog: Bool
    public let isInteger: Bool
    public let endsOpen: Bool       // the top of the range means "no limit", which models store as 0
    init(_ id: String, _ label: String, _ lo: Double, _ hi: Double, log: Bool = false, int: Bool = false, endsOpen: Bool = false) {
        self.id = id; self.label = label; range = lo...hi; isLog = log; isInteger = int; self.endsOpen = endsOpen
    }
    /// Maps a value to and from the unit interval, where every search runs.
    public func toUnit(_ v: Double) -> Double {
        if endsOpen && v <= 0 { return 1 }
        let (a, b, x) = isLog ? (log(range.lowerBound), log(range.upperBound), log(max(v, 1e-300))) : (range.lowerBound, range.upperBound, v)
        return min(1, max(0, (x - a) / (b - a)))
    }
    public func fromUnit(_ u: Double) -> Double {
        let u = min(1, max(0, u))
        let v = isLog ? exp(log(range.lowerBound) + u * (log(range.upperBound) - log(range.lowerBound)))
                      : range.lowerBound + u * (range.upperBound - range.lowerBound)
        let r = isInteger ? v.rounded() : v
        return endsOpen && r >= range.upperBound ? 0 : r
    }
}

public struct Algorithm: Sendable, Identifiable {
    public enum Family: String, Sendable, CaseIterable { case linear = "Linear", boosting = "Boosting", trees = "Trees", kernel = "Kernel", neighbors = "Neighbors", bayesian = "Probabilistic", neural = "Neural" }
    public let id: String
    public let name: String
    public let family: Family
    public let defaults: Params
    public let space: [ParamSpec]
    /// Methods whose cost grows with the cube or square of the rows train on at most this many.
    public let rowLimit: Int
    let scales: Bool
    let fit: @Sendable (Matrix, [Double], Objective, Params, Int) throws -> FittedModel

    init(_ id: String, _ name: String, _ family: Family, _ defaults: Params, _ space: [ParamSpec], scales: Bool = true, rowLimit: Int = .max,
         fit: @escaping @Sendable (Matrix, [Double], Objective, Params, Int) throws -> FittedModel) {
        self.id = id; self.name = name; self.family = family; self.defaults = defaults; self.space = space
        self.scales = scales; self.rowLimit = rowLimit; self.fit = fit
    }

    /// Throws a CancellationError when the task was cancelled, because the model is then unfinished.
    public func train(_ X: Matrix, _ y: [Double], _ obj: Objective, params: Params = [:], seed: Int = 42) throws -> FittedModel {
        try Stop.check()
        let m = try fitted(X, y, obj, params: params, seed: seed)
        try Stop.check()
        return m
    }
    private func fitted(_ X: Matrix, _ y: [Double], _ obj: Objective, params: Params, seed: Int) throws -> FittedModel {
        guard X.rows > 1, X.rows == y.count else { throw EidoError("Not enough rows to train \(name).") }
        guard X.cols > 0 else { throw EidoError("No features are left to train on.") }
        var X = X, y = y
        if X.rows > rowLimit {
            var rng = SeededRandom(seed)
            let idx = Array(Array(0..<X.rows).shuffled(using: &rng).prefix(rowLimit))
            X = X.selectRows(idx); y = idx.map { y[$0] }
        }
        let p = defaults.merging(params) { $1 }
        if !scales { return try fit(X, y, obj, p, seed) }
        let mean = X.columnMeans, scale = X.columnScales(means: mean)
        var tm = 0.0, ts = 1.0
        if !obj.isClassification {
            tm = Stats.mean(y); ts = Stats.std(y); if ts < 1e-12 { ts = 1 }
            y = y.map { ($0 - tm) / ts }
        }
        return .scaled(mean: mean, scale: scale, targetMean: tm, targetScale: ts, inner: try fit(X.standardized(mean, scale), y, obj, p, seed))
    }
}

public enum Catalog {
    public static func algorithms(for obj: Objective) -> [Algorithm] { obj.isClassification ? classifiers : regressors }
    public static func find(_ id: String, _ obj: Objective) -> Algorithm? { algorithms(for: obj).first { $0.id == id } }

    private static let depth = ParamSpec("max_depth", "Max depth", 2, 15, int: true, endsOpen: true)
    private static let trees = ParamSpec("n_estimators", "Trees", 50, 500, int: true)
    private static let rate = ParamSpec("learning_rate", "Learning rate", 0.01, 0.4, log: true)
    private static let sub = ParamSpec("subsample", "Row sample", 0.5, 1)
    private static let cols = ParamSpec("max_features", "Feature sample", 0.2, 1)
    private static let leaf = ParamSpec("min_samples_leaf", "Min rows per leaf", 1, 30, log: true, int: true)
    private static let l2 = ParamSpec("reg_lambda", "L2 regularization", 0.01, 30, log: true)
    private static func alpha(_ lo: Double = 1e-4, _ hi: Double = 100) -> ParamSpec { ParamSpec("alpha", "Regularization", lo, hi, log: true) }
    private static let C = ParamSpec("C", "C", 0.01, 100, log: true)
    private static let gamma = ParamSpec("gamma", "Kernel width factor", 0.05, 10, log: true)

    private static func options(_ p: Params, features: Int) -> GrowOptions {
        var o = GrowOptions()
        o.maxDepth = Int(p["max_depth"] ?? 0) <= 0 ? 64 : Int(p["max_depth"]!)
        o.minSamplesLeaf = max(1, Int(p["min_samples_leaf"] ?? 1))
        o.lambda = p["reg_lambda"] ?? 0
        o.minChildWeight = p["min_child_weight"] ?? 0
        o.featureFraction = p["max_features"] ?? 1
        if o.featureFraction <= 0 { o.featureFraction = Double(features).squareRoot() / Double(max(1, features)) }
        if let l = p["num_leaves"], l > 1 { o.maxLeaves = Int(l) }
        return o
    }

    // Tree learners are shared by both tasks. max_depth 0 means unlimited; max_features 0 means square root.
    private static func treeFamily(_ classify: Bool) -> [Algorithm] {
        let mtry = classify ? 0.0 : 1.0, s = classify ? "Classifier" : "Regressor"
        func boosted(_ id: String, _ name: String, _ d: Params, _ space: [ParamSpec], _ tweak: @escaping @Sendable (inout GrowOptions) -> Void = { _ in }) -> Algorithm {
            // Spelled out so the settings shown to people match what training uses.
            Algorithm(id, name, .boosting, ["subsample": 1, "max_features": 1, "reg_lambda": 0, "min_samples_leaf": 1].merging(d) { $1 }, space, scales: false) { X, y, obj, p, seed in
                var o = options(p, features: X.cols); tweak(&o)
                return .trees(TreeLearners.boost(X, y, obj, w: nil, rounds: Int(p["n_estimators"]!), rate: p["learning_rate"]!, subsample: p["subsample"] ?? 1, options: o, seed: seed))
            }
        }
        return [
            boosted("catboost", "CatBoost-style Symmetric Trees", ["n_estimators": 300, "learning_rate": 0.06, "max_depth": 6, "reg_lambda": 3],
                    [trees, rate, ParamSpec("max_depth", "Max depth", 3, 8, int: true), l2, sub]) { $0.oblivious = true },
            boosted("lightgbm", "LightGBM-style Leaf-wise Boosting", ["n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "min_samples_leaf": 20, "max_depth": 0, "min_child_weight": 1e-3],
                    [trees, rate, ParamSpec("num_leaves", "Leaves", 4, 128, log: true, int: true), leaf, l2, sub, cols]),
            boosted("xgboost", "XGBoost-style Boosting", ["n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "reg_lambda": 1, "min_child_weight": 1],
                    [trees, rate, ParamSpec("max_depth", "Max depth", 2, 10, int: true), l2, sub, cols, ParamSpec("min_child_weight", "Min child weight", 0.5, 20, log: true)]),
            boosted("gbr", "Gradient Boosting \(s)", ["n_estimators": 100, "learning_rate": 0.1, "max_depth": 3],
                    [trees, rate, ParamSpec("max_depth", "Max depth", 2, 8, int: true), leaf, sub, cols]),
            Algorithm("rf", "Random Forest", .trees, ["n_estimators": 100, "max_depth": 0, "min_samples_leaf": 1, "max_features": mtry], [trees, depth, leaf, cols], scales: false) { X, y, obj, p, seed in
                .trees(TreeLearners.forest(X, y, obj, w: nil, count: Int(p["n_estimators"]!), bootstrap: true, options: options(p, features: X.cols), seed: seed))
            },
            Algorithm("et", "Extra Trees", .trees, ["n_estimators": 100, "max_depth": 0, "min_samples_leaf": 1, "max_features": mtry], [trees, depth, leaf, cols], scales: false) { X, y, obj, p, seed in
                var o = options(p, features: X.cols); o.randomThresholds = true
                return .trees(TreeLearners.forest(X, y, obj, w: nil, count: Int(p["n_estimators"]!), bootstrap: false, options: o, seed: seed))
            },
            Algorithm("dt", "Decision Tree", .trees, ["max_depth": 0, "min_samples_leaf": 1], [depth, leaf], scales: false) { X, y, obj, p, seed in
                .trees(TreeLearners.forest(X, y, obj, w: nil, count: 1, bootstrap: false, options: options(p, features: X.cols), seed: seed))
            },
            Algorithm("ada", "AdaBoost", .boosting, ["n_estimators": 50, "learning_rate": 1, "max_depth": classify ? 1 : 3],
                      [trees, ParamSpec("learning_rate", "Learning rate", 0.05, 2, log: true), ParamSpec("max_depth", "Max depth", 1, 6, int: true)], scales: false) { X, y, obj, p, seed in
                .trees(TreeLearners.adaBoost(X, y, obj, rounds: Int(p["n_estimators"]!), rate: p["learning_rate"]!, depth: Int(p["max_depth"]!), seed: seed))
            },
        ]
    }
    private static let common: [Algorithm] = [
        Algorithm("knn", "K Nearest Neighbors", .neighbors, ["n_neighbors": 5, "distance": 0],
                  [ParamSpec("n_neighbors", "Neighbors", 1, 40, log: true, int: true), ParamSpec("distance", "Distance weighting", 0, 1, int: true)]) { X, y, obj, p, _ in
            .neighbors(NeighborModel(X: X, y: y, k: Int(p["n_neighbors"]!), distanceWeighted: p["distance"]! > 0.5, objective: obj))
        },
        Algorithm("mlp", "Neural Network (MLP)", .neural, ["hidden": 100, "layers": 1, "alpha": 1e-4, "learning_rate": 3e-3, "epochs": 200],
                  [ParamSpec("hidden", "Hidden units", 16, 256, log: true, int: true), ParamSpec("layers", "Hidden layers", 1, 3, int: true), alpha(1e-5, 1),
                   ParamSpec("learning_rate", "Learning rate", 1e-4, 3e-2, log: true)]) { X, y, obj, p, seed in
            Learners.perceptron(X, y, obj, hidden: [Int](repeating: Int(p["hidden"]!), count: Int(p["layers"]!)), alpha: p["alpha"]!, rate: p["learning_rate"]!, epochs: Int(p["epochs"]!), seed: seed)
        },
    ]
    private static func regression(_ id: String, _ name: String, _ d: Params, _ space: [ParamSpec], family: Algorithm.Family = .linear, rowLimit: Int = .max,
                                   _ f: @escaping @Sendable (Matrix, [Double], Params, Int) -> FittedModel) -> Algorithm {
        Algorithm(id, name, family, d, space, rowLimit: rowLimit) { X, y, _, p, seed in f(X, y, p, seed) }
    }
    private static func share(_ p: Params, _ X: Matrix) -> Int { max(1, Int((p["features"]! * Double(X.cols)).rounded())) }
    private static let featureShare = ParamSpec("features", "Share of features kept", 0.05, 1)

    public static let regressors: [Algorithm] = treeFamily(false) + common + [
        regression("lr", "Linear Regression", [:], []) { X, y, _, _ in let r = Learners.ridgeSolve(X, Learners.column(y), alpha: 0); return Learners.linear(r.0.data, r.1[0]) },
        regression("ridge", "Ridge", ["alpha": 1], [alpha(1e-3, 1000)]) { X, y, p, _ in let r = Learners.ridgeSolve(X, Learners.column(y), alpha: p["alpha"]!); return Learners.linear(r.0.data, r.1[0]) },
        regression("lasso", "Lasso", ["alpha": 0.01], [alpha(1e-4, 1)]) { X, y, p, _ in Learners.linear(Learners.elasticNet(X, y, alpha: p["alpha"]!, l1: 1), 0) },
        regression("en", "Elastic Net", ["alpha": 0.01, "l1_ratio": 0.5], [alpha(1e-4, 1), ParamSpec("l1_ratio", "L1 share", 0.02, 1)]) { X, y, p, _ in Learners.linear(Learners.elasticNet(X, y, alpha: p["alpha"]!, l1: p["l1_ratio"]!), 0) },
        regression("lar", "Least Angle Regression", ["features": 1], [featureShare]) { X, y, p, _ in Learners.linear(Learners.leastAngle(X, y, maxFeatures: share(p, X), alpha: 0, lasso: false), 0) },
        regression("llar", "Lasso Least Angle Regression", ["alpha": 0.01], [alpha(1e-4, 1)]) { X, y, p, _ in Learners.linear(Learners.leastAngle(X, y, maxFeatures: X.cols, alpha: p["alpha"]!, lasso: true), 0) },
        regression("omp", "Orthogonal Matching Pursuit", ["features": 0.3], [featureShare]) { X, y, p, _ in Learners.linear(Learners.matchingPursuit(X, y, features: share(p, X)), 0) },
        regression("br", "Bayesian Ridge", [:], [], family: .bayesian) { X, y, _, _ in Learners.linear(Learners.bayesianRidge(X, y, perFeature: false), 0) },
        regression("ard", "Automatic Relevance Determination", [:], [], family: .bayesian) { X, y, _, _ in Learners.linear(Learners.bayesianRidge(X, y, perFeature: true), 0) },
        regression("par", "Passive Aggressive", ["C": 0.01, "epsilon": 0.1], [ParamSpec("C", "C", 1e-4, 1, log: true), ParamSpec("epsilon", "Insensitivity", 0.001, 0.5, log: true)]) { X, y, p, s in Learners.passiveAggressive(X, y, C: p["C"]!, epsilon: p["epsilon"]!, seed: s) },
        regression("ransac", "RANSAC", ["trials": 100], [ParamSpec("trials", "Trials", 20, 500, int: true)]) { X, y, p, s in Learners.ransac(X, y, trials: Int(p["trials"]!), seed: s) },
        regression("tr", "Theil-Sen", ["subsets": 300], [ParamSpec("subsets", "Subsets", 50, 1000, int: true)]) { X, y, p, s in Learners.theilSen(X, y, subsets: Int(p["subsets"]!), seed: s) },
        regression("huber", "Huber", ["epsilon": 1.35, "alpha": 1e-4], [ParamSpec("epsilon", "Outlier threshold", 1, 3), alpha(1e-5, 100)]) { X, y, p, _ in Learners.huber(X, y, epsilon: p["epsilon"]!, alpha: p["alpha"]!) },
        regression("kr", "Kernel Ridge", ["alpha": 0.1, "gamma": 0.3], [alpha(1e-3, 10), gamma], family: .kernel, rowLimit: 3000) { X, y, p, _ in Learners.kernelRidge(X, y, alpha: p["alpha"]!, gammaFactor: p["gamma"]!) },
        regression("svm", "Support Vector Regression", ["C": 1, "epsilon": 0.1, "gamma": 1], [C, ParamSpec("epsilon", "Insensitivity", 0.001, 0.5, log: true), gamma], family: .kernel, rowLimit: 5000) { X, y, p, s in Learners.supportVector(X, y, .regression, C: p["C"]!, gammaFactor: p["gamma"]!, epsilon: p["epsilon"]!, seed: s) },
    ]

    private static func classifier(_ id: String, _ name: String, _ d: Params, _ space: [ParamSpec], family: Algorithm.Family = .linear, rowLimit: Int = .max,
                                   _ f: @escaping @Sendable (Matrix, [Double], Int, Params, Int) -> FittedModel) -> Algorithm {
        Algorithm(id, name, family, d, space, rowLimit: rowLimit) { X, y, o, p, seed in f(X, y, o.outputs, p, seed) }
    }
    private static let shrinkage = ParamSpec("shrinkage", "Covariance shrinkage", 0, 0.9)
    public static let classifiers: [Algorithm] = treeFamily(true) + common + [
        classifier("lr", "Logistic Regression", ["C": 1], [C]) { X, y, k, p, _ in Learners.logistic(X, y, classes: k, C: p["C"]!, w: nil) },
        classifier("ridge", "Ridge Classifier", ["alpha": 1], [alpha(1e-3, 1000)]) { X, y, k, p, _ in Learners.ridgeClassifier(X, y, classes: k, alpha: p["alpha"]!) },
        classifier("lda", "Linear Discriminant Analysis", ["shrinkage": 0], [shrinkage], family: .bayesian) { X, y, k, p, _ in Learners.lda(X, y, classes: k, shrinkage: p["shrinkage"]!) },
        classifier("qda", "Quadratic Discriminant Analysis", ["shrinkage": 0.01], [shrinkage], family: .bayesian) { X, y, k, p, _ in Learners.qda(X, y, classes: k, shrinkage: p["shrinkage"]!) },
        classifier("nb", "Naive Bayes", ["smoothing": 1e-9], [ParamSpec("smoothing", "Variance smoothing", 1e-10, 1, log: true)], family: .bayesian) { X, y, k, p, _ in Learners.naiveBayes(X, y, classes: k, smoothing: p["smoothing"]!) },
        classifier("svm", "SVM, Linear Kernel", ["C": 1], [C], family: .kernel) { X, y, k, p, s in Learners.linearSVM(X, y, classes: k, C: p["C"]!, seed: s) },
        classifier("rbfsvm", "SVM, Radial Kernel", ["C": 1, "gamma": 1], [C, gamma], family: .kernel, rowLimit: 5000) { X, y, k, p, s in
            Learners.supportVector(X, y, .classification(classes: k), C: p["C"]!, gammaFactor: p["gamma"]!, epsilon: -1, seed: s) },
        classifier("gpc", "Gaussian Process", ["gamma": 0.5, "variance": 4], [gamma, ParamSpec("variance", "Signal variance", 0.2, 50, log: true)], family: .bayesian, rowLimit: 1000) { X, y, k, p, _ in
            Learners.gaussianProcess(X, y, classes: k, gammaFactor: p["gamma"]!, variance: p["variance"]!) },
    ]
}
