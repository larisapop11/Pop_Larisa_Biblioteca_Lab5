using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;

var ml = new MLContext(seed: 1);

IDataView data = ml.Data.LoadFromTextFile<BookRating>(
    "book-ratings.csv",
    hasHeader: true,
    separatorChar: ',');

var split = ml.Data.TrainTestSplit(data, testFraction: 0.2);

var trainRatings = ml.Data
    .CreateEnumerable<BookRating>(split.TrainSet, reuseRowObject: false)
    .ToList();

var testRatings = ml.Data
    .CreateEnumerable<BookRating>(split.TestSet, reuseRowObject: false)
    .ToList();

Console.WriteLine($"Total evaluari: {trainRatings.Count + testRatings.Count}");
Console.WriteLine($"Evaluari antrenare: {trainRatings.Count}");
Console.WriteLine($"Evaluari test: {testRatings.Count}");

var random = new Random(1);

var shuffledRatings = trainRatings
    .OrderBy(r => random.Next())
    .ToList();

var configurations = new[]
{
    (Name: "C1", Fraction: 1.0),
    (Name: "C2", Fraction: 0.3),
    (Name: "C3", Fraction: 0.6)
};

foreach (var config in configurations)
{
    var experimentMl = new MLContext(seed: 1);

    int count = (int)(shuffledRatings.Count * config.Fraction);

    var subset = shuffledRatings
        .Take(count)
        .ToList();

    Console.WriteLine(
        $"{config.Name}: {config.Fraction:P0} - {subset.Count} evaluari");

    var trainData = ml.Data.LoadFromEnumerable(subset);

    var options = new MatrixFactorizationTrainer.Options
    {
        MatrixColumnIndexColumnName = "UserKey",
        MatrixRowIndexColumnName = "BookKey",
        LabelColumnName = "Label",
        NumberOfThreads = 1,
        NumberOfIterations = 20,
        ApproximationRank = 16
    };

    var pipeline = ml.Transforms.Conversion
        .MapValueToKey("UserKey", "UserId")
        .Append(ml.Transforms.Conversion
            .MapValueToKey("BookKey", "BookId"))
        .Append(ml.Recommendation().Trainers
            .MatrixFactorization(options));

    var model = pipeline.Fit(trainData);

    Console.WriteLine("Model antrenat cu succes!");

    var testData = ml.Data.LoadFromEnumerable(testRatings);

    var predictions = model.Transform(testData);

    var scores = predictions.GetColumn<float>("Score").ToList();

    int invalidCount = scores.Count(s => !float.IsFinite(s));

    Console.WriteLine($"Total predictii: {scores.Count}");
    Console.WriteLine($"Predictii invalide: {invalidCount}");

    var labels = predictions.GetColumn<float>("Label").ToList();

    double averageRating = subset.Average(r => r.Rating);

    double squaredError = 0;

    for (int i = 0; i < scores.Count; i++)
    {
        double predicted = float.IsFinite(scores[i])
            ? scores[i]
            : averageRating;

        squaredError += Math.Pow(labels[i] - predicted, 2);
    }

    double rmse = Math.Sqrt(squaredError / scores.Count);

    Console.WriteLine($"RMSE = {rmse:F4}");

    Console.WriteLine();

}

public class BookRating
{
    [LoadColumn(0)]
    public float UserId { get; set; }

    [LoadColumn(1)]
    public float BookId { get; set; }

    [LoadColumn(2), ColumnName("Label")]
    public float Rating { get; set; }
}
