using Biblioteca.Data;
using Biblioteca.Models;
using Microsoft.EntityFrameworkCore;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;

namespace Biblioteca.Services;

public class RecommenderTrainer(LibraryContext db, IWebHostEnvironment env)
{
    public async Task<(double Rmse, int Count)> TrainAsync()
    {
        var ratings = await db.Rating.AsNoTracking()
            .OrderBy(r => r.ID)
            .Select(r => new BookRating
            {
                UserId = r.ReaderId,
                BookId = r.BookID,
                Rating = r.Stars
            }).ToListAsync();

        var ml = new MLContext(seed: 1);

        var data = ml.Data.LoadFromEnumerable(ratings);
        var split = ml.Data.TrainTestSplit(data, testFraction: 0.2);

        var trainRatings = ml.Data.CreateEnumerable<BookRating>(
            split.TrainSet, reuseRowObject: false).ToList();

        var random = new Random(1);
        var shuffledRatings = trainRatings
            .OrderBy(r => random.Next()).ToList();

        var trainData = ml.Data.LoadFromEnumerable(shuffledRatings);

        var options = new MatrixFactorizationTrainer.Options
        {
            MatrixColumnIndexColumnName = "UserKey",
            MatrixRowIndexColumnName = "BookKey",
            LabelColumnName = "Label",
            NumberOfIterations = 20,
            ApproximationRank = 16,
            NumberOfThreads = 1
        };

        var pipeline = ml.Transforms.Conversion
            .MapValueToKey("UserKey", "UserId")
            .Append(ml.Transforms.Conversion
                .MapValueToKey("BookKey", "BookId"))
            .Append(ml.Recommendation().Trainers
                .MatrixFactorization(options));

        var model = pipeline.Fit(trainData);

        var predictions = ml.Data.CreateEnumerable<EvaluationPrediction>(
            model.Transform(split.TestSet),
            reuseRowObject: false).ToList();

        var averageRating = trainRatings.Average(r => r.Rating);

        double rmse = Math.Sqrt(predictions.Average(p =>
        {
            var score = float.IsFinite(p.Score)
                ? p.Score
                : averageRating;

            return Math.Pow(score - p.Rating, 2);
        }));

        var path = Path.Combine(env.ContentRootPath,
            "MLModels", "BookRecommender.zip");

        ml.Model.Save(model, trainData.Schema, path);

        return (rmse, trainRatings.Count);
    }

    private class EvaluationPrediction
    {
        [ColumnName("Label")]
        public float Rating { get; set; }

        public float Score { get; set; }
    }
}