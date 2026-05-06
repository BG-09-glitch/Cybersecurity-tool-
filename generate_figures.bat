@echo off
cd /d "%~dp0"
echo Generating PNG figures...
python plot_feature_distribution_standardscaler.py
if errorlevel 1 goto err
python plot_raw_vs_cleaned_log_distributions.py
if errorlevel 1 goto err
python plot_pearson_correlation_heatmap.py
if errorlevel 1 goto err
python plot_roc_three_models.py
if errorlevel 1 goto err
python plot_per_attack_type_performance.py
if errorlevel 1 goto err
python plot_detection_vs_contamination.py
if errorlevel 1 goto err
python plot_comparative_model_performance_summary.py
if errorlevel 1 goto err
python generate_table_4_1.py
if errorlevel 1 goto err
echo.
echo Done. PNG files:
echo   feature_distribution_before_after_standardscaler.png
echo   raw_vs_cleaned_log_distributions.png
echo   pearson_correlation_candidate_features.png
echo   roc_curves_three_models.png
echo   per_attack_type_detection_performance.png
echo   detection_performance_vs_contamination.png
echo   comparative_model_performance_summary.png
echo   table_4_1.png
goto end
:err
echo Failed. Install deps: pip install matplotlib numpy scikit-learn
:end
pause
