# Train Delay Prediction (Tampere–Helsinki)

Project target: **Fifteen minutes before a train leaves Tampere, how likely is it to arrive in Helsinki at least five minutes late?**
For a passenger with 15 minutes between connections, getting off the train and walking from the platform to the next stop might take ten minutes. A five-minute delay could use up the entire buffer.

Using nearly three years of historical railway data from Digitraffic, I developed a model that estimates the probability of a late arrival for each journey. The project covers the complete machine learning workflow, from processing raw railway data and reconstructing historical operating conditions to model selection, probability calibration assessment and evaluation on unseen journeys.

The next step is to turn the historical experiment into a working prediction service using live data from Digitraffic. This involves moving reusable notebook code into Python modules, developing a prediction API and building a passenger-facing interface. Before making predictions publicly available, I would evaluate the service under real operating conditions and monitor how well predicted probabilities match actual outcomes.

## Results

The final ensemble model combines a multilayer perceptron (MLP) and XGBoost. It was evaluated on 2,414 journeys from October and November 2026. I used a class prevalence baseline for comparison. This baseline assigns every journey the same probability of delay, based on the proportion of late arrivals in the training data.

| Metric | Baseline | Final model |
|---|---:|---:|
| Log loss ↓ | 0.633 | 0.564 |
| ROC-AUC ↑ | 0.500 | 0.688 |
| Average precision ↑ | 29.5% | 47.5% |

### How well does the model distinguish between risk categories?

I divided the journeys into risk categories based on the predicted probabilities. For each category, I compared the average predicted probability with the proportion of journeys that actually arrived late. For example, the model estimated an average delay risk of 44.0% for journeys in the higher risk category, while 47.1% of those journeys arrived late. The closer these two values are, the better calibrated the predictions are within that risk category.

![Predicted probabilities and observed late rates](predictionsvsobserved.png)

The overall late rate increased from 19.8% in the combined training and validation set to 29.5% in the test set. Even with this increase, the predicted probabilities remained within 2.7–4.1 percentage points of the observed late rates across all three risk categories. However, the model consistently underestimated the risk of late arrivals. 

## Pipeline

The project consists of six Jupyter notebooks that can be run individually or as an automated pipeline. Each experiment has its own configuration, datasets and model artifacts, allowing multiple experiments to be run without overwriting previous results.
```mermaid
flowchart TD
    A["Digitraffic historical data"]

    subgraph Pipeline["ML Pipeline"]
        B["Data validation and cleaning"]
        C["Feature engineering and selection"]
        D["Model training and evaluation"]
        B --> C --> D
    end

    E[("Experiment storage")]
    F["Exported models and model cards"]

    A --> B
    D --> E
    D --> F

    classDef source stroke:#278A85,color:#172B2A
    classDef process stroke:#78658F,color:#30243E
    classDef storage stroke:#E76F9D,color:#54263A

    class A source
    class B,C,D process
    class E,F storage

    style Pipeline fill:#F7F3FB,stroke:#78658F,color:#78658F
```

Each experiment maintains a manifest containing the selected features and SHA-256 hashes of the generated datasets and model artifacts. The notebooks verify these hashes before using the artifacts in subsequent stages. The final trained models and their model card are exported separately for future use in a prediction service.

## Methods

### Data split
The data was split chronologically to simulate how the model would perform on future journeys.

| Dataset | Period | Journeys |
|---|---|---:|
| Training | January 2024 – August 2026 | 38,434 |
| Validation | September 2026 | 1,234 |
| Test | October – November 2026 | 2,414 |


### Feature engineering

One of the main challenges was reconstructing the information that would have been available 15 minutes before each scheduled departure. For example, a train that departed Tampere two hours earlier might still be on its way to Helsinki. Including its arrival delay would introduce data leakage. Historical features were therefore calculated using only journeys that arrived in Helsinki before the prediction cutoff.

The following features were evaluated:
- **Timetable features** – scheduled departure time and journey duration.
- **Calendar features** – day of the week, day of the month, month and Finnish public holidays.
- **Rolling window features** – arrival counts and late arrival rates over the previous 1, 2 and 24 hours.
- **Lag features** – arrival delays and elapsed time since the two most recent arrivals.


### Model selection

I initially evaluated six classification algorithms using validation log loss as the primary selection metric, since my objective was to estimate the probability of late arrivals. MLP performed best individually, while both XGBoost and Random Forest performed well in combination with MLP. Given the available computational resources, I focused further hyperparameter optimisation on MLP and XGBoost. A weighted ensemble of 70% MLP and 30% XGBoost achieved the lowest validation log loss, although the improvement over MLP alone was small. I also evaluated the MLP's sensitivity to random initialisation using ten different seeds before retraining both models on the combined training and validation datasets for final testing.

## Limitations and next steps

I used September 2026 to select features, tune hyperparameters and compare models. Repeatedly evaluating configurations against the same month may have favoured models that performed particularly well under the conditions observed in September. The next step is to introduce an expanding-window validation scheme.

The proportion of late arrivals increased from 19.8% in the combined training and validation set to 29.5% in the test set. The increase was larger than expected, even compared with the same months in previous years. Although the model continued to distinguish between risk categories, it underestimated the probability of late arrivals across all three. Given the model's limited predictive performance and its tendency to underestimate delay risk, further experimentation with additional features is needed.

Some trains originate elsewhere and pass through Tampere on their way to Helsinki. By the time I make the prediction, I may already know whether the train is running behind schedule. Incorporating this information could help the model distinguish between delays affecting an individual train and more widespread disruptions on the route.

## Lessons learned

As the project evolved, the notebooks became increasingly interdependent. Maintaining reproducibility, tracking experiment configurations and verifying data and model provenance introduced considerably more complexity than initially anticipated.

If starting again, I would move reusable data processing and model training logic into Python modules earlier, keeping notebooks primarily for exploration, experimentation and visualisation.


## Notebooks

See the [notebook guide](Notebooks/README.md) for environment requirements, data availability and instructions for exploring the included example experiment.

| Notebook | What it covers |
| --- | --- |
| [0 · Run the pipeline](Notebooks/0_pipeline.ipynb) | Set the experiment dates and run the notebooks in order. |
| [1 · Validate and clean journeys](Notebooks/1_data_validation_cleaning.ipynb) | Match departures to arrivals, check date coverage and remove cancelled or incomplete journeys. |
| [2 · Explore delays](Notebooks/2_target_temporal_eda.ipynb) | Examine early and late arrivals and how delay patterns vary over time. |
| [3 · Build and select features](Notebooks/3_feature_engineering.ipynb) | Reconstruct the information available at prediction time and evaluate groups of features. |
| [4 · Compare models](Notebooks/4_model_feasibility.ipynb) | Screen six model families, compare MLP and XGBoost individually and in combination, and set risk thresholds. |
| [5 · Evaluate the final model](Notebooks/5_final_model_test.ipynb) | Refit on training and validation data, then compare predictions with actual arrivals in the held-out test period. |


## Data source and licence

[Fintraffic / Digitraffic](https://www.digitraffic.fi/en/railway-traffic/) provides the historical railway data under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The notebooks filter the original records to the Tampere–Helsinki route, match timetable events, remove cancelled and incomplete journeys, and derive features and delay labels. [Fintraffic’s terms of service](https://www.digitraffic.fi/en/terms-of-service/).
