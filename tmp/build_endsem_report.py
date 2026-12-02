from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path.cwd()
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
RUN = ROOT / "artifacts/runs/20261202T173324Z_36f5ab7e"
FIG = RUN / "figures"

doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(0.7)
sec.left_margin = Inches(0.8); sec.right_margin = Inches(0.8)

styles = doc.styles
styles['Normal'].font.name = 'Times New Roman'; styles['Normal'].font.size = Pt(11)
styles['Normal']._element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman')
styles['Normal']._element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
styles['Normal'].paragraph_format.space_after = Pt(6)
styles['Normal'].paragraph_format.line_spacing = 1.15
for name, size, before, after in [('Title', 18, 0, 16), ('Heading 1', 15, 15, 7), ('Heading 2', 12, 10, 5), ('Heading 3', 11, 8, 3)]:
    s = styles[name]; s.font.name = 'Times New Roman'; s.font.size = Pt(size); s.font.bold = True
    s.font.color.rgb = RGBColor(0,0,0); s._element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman'); s._element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
    s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(after)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)
def borders(cell):
    tcPr = cell._tc.get_or_add_tcPr(); tb = OxmlElement('w:tcBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        el = OxmlElement(f'w:{edge}'); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'D9D9D9'); tb.append(el)
    tcPr.append(tb)
def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr(); el = OxmlElement('w:tblHeader'); el.set(qn('w:val'), 'true'); trPr.append(el)
def table(headers, rows, widths=None, font_size=9):
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.style = 'Table Grid'
    hdr = t.rows[0]; set_repeat_table_header(hdr)
    for i, h in enumerate(headers):
        c=hdr.cells[i]; c.text=str(h); shade(c,'1F4E78'); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for r in c.paragraphs[0].runs: r.font.bold=True; r.font.color.rgb=RGBColor(255,255,255); r.font.size=Pt(font_size)
        borders(c)
    for rix, row in enumerate(rows):
        cells=t.add_row().cells
        for i,v in enumerate(row):
            cells[i].text=str(v); cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if rix%2==1: shade(cells[i],'F2F6F9')
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1)
                for run in p.runs: run.font.size=Pt(font_size)
            borders(cells[i])
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)
    return t
def p(text='', boldlead=None):
    par=doc.add_paragraph()
    if boldlead and text.startswith(boldlead):
        par.add_run(boldlead).bold=True; par.add_run(text[len(boldlead):])
    else: par.add_run(text)
    par.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    return par
def bullets(items):
    for item in items:
        x=doc.add_paragraph(style='List Bullet'); x.add_run(item); x.paragraph_format.space_after=Pt(2)
def caption(text):
    q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=q.add_run(text); r.italic=True; r.font.size=Pt(9)
def fig(file, text, width=6.25):
    path=FIG/file
    if path.exists():
        q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.add_run().add_picture(str(path), width=Inches(width)); caption(text)
def pagebreak(): doc.add_page_break()
def footer(section):
    par=section.footer.paragraphs[0]; par.alignment=WD_ALIGN_PARAGRAPH.CENTER
    par.add_run('BTP End Semester Report | Petrol Demand and Retail Price Forecasting | ')
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); par._p.append(field)
footer(sec)

# Cover
for _ in range(4): doc.add_paragraph()
q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.add_run('B.Tech Project BTP End Semester Report').bold=True
q=doc.add_paragraph(style='Title'); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.add_run('Machine Learning Based Forecasting of Petrol Demand and Retail Price')
q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.add_run('Using Socio Economic Mobility and Market Variables').italic=True
for _ in range(4): doc.add_paragraph()
for line in ['Students: Omesh Mehta 2301CB32 and Ankit Chatterjee 2301CB57', 'Supervisor: Dr Nitin Dutt Chaturvedi', 'Department of Chemical Engineering', 'Indian Institute of Technology Patna', 'Date of submission: 03 December 2026']:
    q=doc.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.add_run(line)
pagebreak()

doc.add_heading('Abstract', level=1)
p('This report presents the completed implementation and evaluation of a two-stage framework for forecasting all-India monthly petrol demand and Delhi retail petrol price. The first stage forecasts motor-spirit demand from lagged demand, activity, mobility, calendar, weather and market variables. It compares benchmark, statistical, machine-learning, LSTM and physically interpretable hybrid models. The second stage tests whether an out-of-fold demand forecast improves a retail-price forecast beyond current price, crude, foreign exchange and tax variables. The monthly dataset spans April 2011 to October 2026, with 187 observations. The final 24 months, November 2024 to October 2026, are held out untouched for the reported test results.')
p('Demand is forecastable with useful accuracy: the best test-window MAPE is 1.49% at one month, and seasonal drift performs best at three, six and twelve months with MAPE of 1.54%, 1.48% and 1.88%. The development-selected models retain low error on the holdout: LSTM at one and twelve months and seasonal drift at three and six months. The hybrid fleet-times-intensity formulation is comparable to the chosen direct model at three of four horizons, supporting its use where interpretability matters. In contrast, Delhi retail price is highly persistent and policy-step driven. No-change is selected at three, six and twelve months; neither market variables nor forecast demand gives a statistically significant improvement over the market-only comparator. The main contribution is therefore not a claim that all fuel prices are predictable from demand, but a leakage-aware empirical result: demand contains usable forecasting signal, whereas administered retail-price changes require policy and tax information that is absent from the present feature set.')
p('Keywords: petrol demand; motor spirit; retail petrol price; machine learning; time-series forecasting; LSTM; hybrid model; India.')

doc.add_heading('Contents', level=1)
for item in ['1 Introduction', '2 Objectives and Hypotheses', '3 Data Foundation and Readiness', '4 Methodology and Implementation', '5 Experimental Protocol', '6 Results and Discussion', '7 Forecasts and Scenario Analysis', '8 Reproducibility, Limitations and Future Work', '9 Conclusion', 'References']:
    doc.add_paragraph(item, style='List Number')
pagebreak()

doc.add_heading('1 Introduction', level=1)
doc.add_heading('1.1 Background and completed scope', level=2)
p('Petrol, reported in Indian official statistics as motor spirit, remains a major road-transport fuel. Consumption depends on the vehicle fleet, utilisation, economic activity, retail price, weather, calendar effects and the diffusion of alternatives such as electric vehicles. Retail price has a different mechanism: it is shaped by international product and crude costs, exchange rates, central and state taxes and oil-marketing-company price decisions. These distinct mechanisms motivate the project’s demand-first design rather than a purely univariate price extrapolation.')
p('The implemented project covers all-India monthly petrol demand and Delhi monthly mean retail price over April 2011 to October 2026. The first target is demand in thousand metric tonnes; the second is the Delhi retail selling price in rupees per litre. Forecast horizons are one, three, six and twelve months. The report completes the design proposed at mid-semester: dataset assembly, source auditing, feature engineering, model fitting, rolling-origin evaluation, statistical comparison, scenario generation and a local forecast interface.')
doc.add_heading('1.2 Reporting convention', level=2)
table(['Statement type','Meaning in this report','Treatment'],[['Observed','Official target or external series recorded in the data pipeline','Reported as data evidence'],['Estimated','Deterministic best estimate used where an explanatory series was unavailable','Explicitly labelled synthetic or estimated'],['Result','Output of the completed pipeline and untouched test evaluation','Reported with window, model and metric']], [1.2,2.8,2.4])
p('Demand and Delhi-price targets are fully observed and are never imputed. Several explanatory drivers are estimated after observed sources are exhausted or unavailable. This distinction is material: the estimates permit a coherent model comparison but limit causal interpretation and prospective operational use until official versions are substituted.')
doc.add_heading('1.3 Research context', level=2)
p('The mid-semester review identified an evidence gap between annual Indian gasoline-demand elasticities, generic price forecasting and a monthly, driver-aware petrol forecasting framework. The completed implementation addresses this gap with common forecast origins, release-lag-safe features, benchmark comparisons and a formal ablation of the demand input in the price stage. The reported evidence is predictive rather than causal.')

doc.add_heading('2 Objectives and Hypotheses', level=1)
doc.add_heading('2.1 Objectives', level=2)
table(['ID','Objective','Completion'],[['O1','Construct a documented monthly dataset for demand, price and drivers.','Completed: 187-month master and source manifest.'],['O2','Build direct and physically interpretable demand forecasts.','Completed: 16 demand-model variants including hybrid.'],['O3','Test whether forecast demand improves retail-price forecasts.','Completed: B0-B4 price ablation.'],['O4','Evaluate without temporal leakage.','Completed: rolling-origin, released-data design and untouched holdout.'],['O5','Provide interpretable diagnostics, forecasts and scenarios.','Completed: importance, diagnostics, intervals and local app.']], [0.45,3.7,2.25])
doc.add_heading('2.2 Hypotheses', level=2)
table(['Hypothesis','Operational test','Verdict on test window'],[['H1: Exogenous drivers improve demand forecasts.','Development-selected driver model versus seasonal naive and SARIMA.','Supported at all four horizons.'],['H2: Hybrid demand is comparable to direct ML.','Forecast-fleet hybrid within 10% MAE of chosen direct model.','Supported at 1, 3 and 12 months; not 6.'],['H3: Forecast demand improves price forecasting.','B4 market plus demand versus B2 market only; DM test.','Rejected at all four horizons.']], [1.45,3.25,1.7])

doc.add_heading('3 Data Foundation and Readiness', level=1)
doc.add_heading('3.1 Targets and temporal coverage', level=2)
p('The prepared master contains 187 monthly rows from April 2011 through October 2026. All-India motor-spirit consumption is taken from PPAC monthly petroleum-product data. Delhi price is reconstructed from dated PPAC retail-selling-price revisions through May 2017, bridged in June 2017, and averaged from daily PPAC metro prices thereafter. The partial November 2026 price observation is excluded from modelling. The final observed month has Delhi petrol at Rs 102.12 per litre.')
fig('fig03_demand_history.png','Figure 1. All-India monthly petrol-demand history used by the pipeline.')
fig('fig04_price_history.png','Figure 2. Delhi monthly retail petrol-price history used by the pipeline.')
doc.add_heading('3.2 Driver construction and provenance', level=2)
p('Observed or externally archived drivers include PPAC product prices, RBI USD/INR reference rates, FRED USD/INR and OECD industrial-production series, rainfall and calendar variables. Driver values are merged through audited patches using fill-only rules, source-status fields and value checks. Where a complete historical series could not be obtained in machine-readable form, the pipeline uses deterministic estimated values for GDP, fleet stock, registrations, EV share, selected tax components, selected FOB gaps, temperature and late-period rainfall or IIP. The estimates are calibrated to available public aggregates or observed overlaps; they do not turn into official observations merely by being reproducible.')
table(['Data element','Coverage / construction','Status in analysis'],[['Demand target','PPAC motor-spirit monthly consumption, Apr 2011-Oct 2026','Observed'],['Delhi price target','Revision events then daily PPAC prices aggregated monthly','Observed'],['Crude, product price, FX','PPAC, RBI and FRED bridge where needed','Observed / derived'],['Activity and mobility','Observed IIP where available; registrations and fleet construction','Mixed observed and estimated'],['Tax, EV and weather','Documented series or deterministic best estimates','Mixed, with estimates flagged']], [1.55,3.25,1.6])
doc.add_heading('3.3 Exploratory evidence', level=2)
p('ADF and KPSS diagnostics indicate that log demand and log price are non-stationary in levels but stationary after log differencing. Year-on-year log changes in IIP, registrations and GDP show high correlation with demand, while crude and retail price are weaker in this descriptive screen. The common COVID-19 shock can inflate such correlations, so they are used for feature selection and interpretation rather than causal claims.')
fig('fig05_correlation_heatmap.png','Figure 3. Correlation structure of the engineered analysis variables.')

doc.add_heading('4 Methodology and Implementation', level=1)
doc.add_heading('4.1 End-to-end architecture', level=2)
p('The project is implemented as a reproducible batch pipeline. Raw inputs and audited update files feed the data layer; preprocessing validates the monthly index and data quality; the feature layer imposes release lags, logs, growth rates, rolling features and calendar flags; the modelling layer runs Stage 1 and Stage 2; and the evaluation layer writes metrics, diagnostics, figures, summaries and a manifest. Each completed run hashes its inputs, records package versions and writes a status record.')
table(['Layer','Main implementation responsibility','Control'],[['Input and acquisition','Raw files, PPAC/RBI/FRED/OECD patches and driver-build scripts','Source manifest and hashes'],['Data and preprocessing','data.py, preprocessing.py, drivers.py','Fill-only merge and range checks'],['Features','features.py','Publication-lag shifts and training-row availability'],['Models','demand.py, models.py, lstm.py, hybrid.py, price_stage.py','Refit at each origin'],['Evaluation','evaluation.py, diagnostics.py, figures.py','Common months, metrics and DM tests']], [1.25,3.3,1.85])
doc.add_heading('4.2 Stage 1 demand models', level=2)
p('The direct specification predicts the future log-demand change relative to the latest released demand. This makes tree models learn changes rather than extrapolate a level trend. Model families comprise naive, seasonal-naive and seasonal-drift benchmarks; SARIMA and damped seasonal ETS; ARIMAX with forecast and oracle drivers; ridge and lasso; decision tree, random forest, gradient boosting and XGBoost; and a compact 12-month-window LSTM averaged across three seeds. The LSTM is implemented in NumPy because deep-learning libraries were unavailable on the project machine.')
doc.add_heading('4.3 Hybrid specification', level=2)
p('The hybrid formulation separates petrol demand into the petrol-using fleet and litres per petrol vehicle. In notation, D(t) = Np(t) x u(t), where Np is the projected petrol fleet and u is learned intensity. Intensity is regressed in log space on retail price, activity, EV share, weather and calendar effects; retransformation uses a smearing adjustment. The formulation provides an interpretable accounting anchor while retaining a data-driven intensity component. It is evaluated with both forecast fleet and oracle fleet to separate forecasting error from structural adequacy.')
doc.add_heading('4.4 Stage 2 retail-price models', level=2)
p('The price stage forecasts log price change. B0 is no change; B1 is ARIMA; B2 is a ridge market model using price, crude, exchange rate, FOB and tax features; B3 maps demand change into price with a calibrated weight; B4 adds an out-of-fold Stage 1 demand forecast to B2. Crucially, Stage 2 is trained on demand forecasts generated at prior origins, never fitted demand values. This makes B4 a genuine forecast-time ablation instead of a leakage-prone in-sample comparison.')

doc.add_heading('5 Experimental Protocol', level=1)
doc.add_heading('5.1 Time-respecting evaluation', level=2)
p('The earliest 81 months, April 2011 to December 2017, establish the initial training base. The development period, January 2018 to October 2024, is used for tuning and model selection. The last 24 months, November 2024 to October 2026, are held out until the final score. At each evaluation origin the training window expands and models are refit. Development origins advance every three months and test origins every month. Forward-chaining tuning uses three 12-month folds separated by a 12-month gap.')
table(['Feature / target','Assumed release lag','Reason'],[['Demand','1 month','Monthly consumption is not available at target month end.'],['IIP','2 months','Conservative publication timing.'],['GDP','5 months','Lower-frequency macro release lag.'],['Market variables and fleet','1 month','Avoids same-month unavailable values.'],['Delhi retail price','0 months','Monthly mean is complete at month end.']], [1.35,1.35,3.7])
doc.add_heading('5.2 Metrics and inference', level=2)
p('Forecasts are evaluated with MAE, MSE, RMSE, MAPE, MASE, R-squared and skill against seasonal naive. MASE below one indicates a lower MAE than a same-month-last-year reference. Diebold-Mariano tests, using HAC variance and the small-sample correction, assess whether observed error differences are statistically distinguishable. Residual checks include Ljung-Box, Jarque-Bera and ARCH-LM tests.')

doc.add_heading('6 Results and Discussion', level=1)
doc.add_heading('6.1 Demand forecasting performance', level=2)
p('Every evaluated demand model beats seasonal naive on the test window. The best available score varies by horizon: XGBoost gives the lowest one-month MAPE at 1.49%, while seasonal drift is strongest at three, six and twelve months. The selected-model results are intentionally reported separately because selection occurred only on the development window; test-window winners are retrospective comparisons and must not be used to rewrite the prior selection decision.')
table(['Horizon','Development-selected model','Test MAE TMT','RMSE TMT','MAPE %','MASE','Skill'],[['1 month','LSTM','91.3','113.2','2.57','0.43','0.52'],['3 months','Seasonal drift','55.2','66.5','1.54','0.26','0.72'],['6 months','Seasonal drift','53.4','65.1','1.48','0.25','0.72'],['12 months','LSTM','116.2','128.1','3.24','0.55','0.72']], [0.8,1.55,0.85,0.85,0.7,0.65,0.65])
fig('fig09_model_comparison_demand.png','Figure 4. Demand-model comparison across forecast horizons.')
fig('fig07_actual_vs_predicted_demand.png','Figure 5. Actual and selected-model demand forecasts on the untouched test window.')
doc.add_heading('6.2 Meaning of H1 and H2', level=2)
p('H1 is supported at every horizon: the development-selected driver model has lower MAE than seasonal naive and SARIMA, and the comparison with seasonal naive is significant at p < 0.001. The SARIMA comparison is significant at six months for LSTM and is directionally favourable at the other horizons. H2 is supported at one, three and twelve months because the forecast-fleet hybrid remains within 10% of the direct model selected on development data. At six months, the hybrid MAPE of 2.49% is competitive but its MAE falls outside the predefined 10% criterion. No hybrid-versus-direct difference is statistically significant, so the evidence supports practical comparability more strongly than categorical superiority.')
doc.add_heading('6.3 Price forecasting performance', level=2)
p('Price results are qualitatively different. Delhi price remained at Rs 94.77 for 18 test months before increasing to Rs 102.12 in May-June 2026. The step was not anticipated by any evaluated model. Consequently, persistence is hard to beat: B0 no change has MAE of Rs 0.31, Rs 0.92, Rs 1.66 and Rs 2.03 at one, three, six and twelve months. Negative R-squared at longer horizons reflects the tiny variance of a flat, step-like target, not a large absolute error.')
table(['Horizon','Selected model','MAE Rs/L','RMSE Rs/L','MAPE %','MASE','Interpretation'],[['1 month','B0 no change','0.31','1.09','0.31','0.05','Near-exact during price freeze'],['3 months','B0 no change','0.92','2.38','0.91','0.16','Persistence remains strongest'],['6 months','B0 no change','1.66','3.41','1.63','0.28','Step timing dominates error'],['12 months','B0 no change','2.03','3.50','2.02','0.33','No reliable advance step signal']], [0.8,1.3,0.75,0.75,0.65,0.65,1.55])
fig('fig09b_model_comparison_price.png','Figure 6. Delhi-price model comparison across forecast horizons.')
fig('fig08_actual_vs_predicted_price.png','Figure 7. Actual and predicted Delhi retail price on the test window.')
doc.add_heading('6.4 Demand-to-price ablation H3', level=2)
p('H3 is rejected at all horizons. Compared with B2 market only, B4 market plus demand has mixed error direction and no statistically significant gain: DM p-values are 0.646, 0.269, 0.354 and 0.512 at one, three, six and twelve months. At one month B4’s MAE is Rs 0.316 against B2’s Rs 0.431, but this small directional difference is not significant; at three and six months B4 is worse. The correct interpretation is bounded: in this dataset and retrospective design, an out-of-fold demand forecast does not materially improve an administered retail-price forecast once the selected market variables are included.')
doc.add_heading('6.5 Diagnostics, importance and sensitivity', level=2)
p('Residual diagnostics for selected demand models show no statistically detectable serial structure at one to six months. The 12-month LSTM residuals exhibit overlap autocorrelation, which is expected to be more difficult at long horizons and should temper confidence in nominal intervals. Permutation analysis places the seasonal-drift anchor first at every horizon, followed by recent demand growth and calendar effects; weather contributes modestly and market prices little. This ranking explains why parsimonious seasonal models compete strongly with more elaborate learners.')
fig('fig06_feature_importance.png','Figure 8. Held-out permutation importance for demand forecasting features.')
p('Sensitivity checks confirm that results move when training span, COVID treatment or estimated-driver availability changes, but the overall demand signal remains. Hybrid output is invariant to the assumed fuel density because density cancels in the fleet-times-intensity formulation. The most cautionary price sensitivity is the demand-weight exercise: forcing a proportional demand-to-price relationship materially increases error, reinforcing the H3 conclusion.')
fig('fig10_residual_acf_demand.png','Figure 9. Residual autocorrelation diagnostics for selected demand forecasts.')

doc.add_heading('7 Forecasts and Scenario Analysis', level=1)
doc.add_heading('7.1 Conditional point forecasts and empirical intervals', level=2)
p('The latest run produces forecasts conditional on the supplied inputs and model assumptions. Eighty-percent ranges use empirical forecast errors from the development period. They express historical predictive dispersion rather than a full structural uncertainty model, and therefore should not be interpreted as policy-event probabilities.')
table(['Stage','Horizon','Target month','Model','Forecast','80% interval'],[['Demand','1 month','Dec 2026','LSTM','3,841 TMT','3,661 to 4,107'],['Demand','3 months','Feb 2027','Seasonal drift','3,604 TMT','3,418 to 3,785'],['Demand','6 months','May 2027','Seasonal drift','4,145 TMT','3,935 to 4,359'],['Demand','12 months','Nov 2027','LSTM','4,130 TMT','3,774 to 4,490'],['Price','1 month','Nov 2026','B0 no change','Rs 102.12/L','Rs 101.21 to 105.14'],['Price','3 months','Jan 2027','B0 no change','Rs 102.12/L','Rs 99.57 to 109.73'],['Price','6 months','Apr 2027','B0 no change','Rs 102.12/L','Rs 97.05 to 114.24'],['Price','12 months','Oct 2027','B0 no change','Rs 102.12/L','Rs 97.38 to 121.71']], [0.65,0.7,1.0,1.3,1.0,1.65], 8.5)
doc.add_heading('7.2 Scenario interpretation', level=2)
p('The fleet scenario gives 12-month hybrid demand forecasts of 3,926, 4,006 and 4,087 TMT when annual fleet growth is adjusted by minus two, zero and plus two percentage points. This is a useful structural scenario because it acts through the hybrid fleet term. A crude-price scenario is less credible for price prediction in the present specification: B2 forecasts Rs 101.0, Rs 98.7 and Rs 96.9 per litre for crude changes of minus 20%, zero and plus 20%, respectively, an implausible direction in this test. It is reported as a diagnostic of model limitation, not as a recommended price outlook.')

doc.add_heading('8 Reproducibility Limitations and Future Work', level=1)
doc.add_heading('8.1 Reproducibility and engineering controls', level=2)
p('The completed run is recorded as 20261202T173324Z_36f5ab7e with status COMPLETED. It logs source-file SHA-256 hashes, configuration, package versions, data coverage, readiness checks and all output hashes. The pipeline fails closed when required inputs, patches or test coverage are incomplete. The repository includes 32 automated tests spanning ingestion, data validation, driver construction, features, models, evaluation and LSTM gradient and leakage checks. This engineering evidence strengthens reproducibility; it does not remove the limitations of retrospective data and estimated drivers.')
doc.add_heading('8.2 Limitations', level=2)
bullets(['Several explanatory variables are deterministic estimates rather than official historical observations; results involving them are sensitivity-dependent.', 'The backtest is retrospective because point-in-time publication vintages are not available for all PPAC historical data.', 'The 24-month test period contains a long price freeze and one major step, reducing the ability of any statistical test to identify stable price-model differences.', 'COVID-19 affects both driver relationships and model selection; exclusion and alternative-sample checks are informative but cannot recreate an unaffected period.', 'Delhi price is an administered target. Market and demand variables alone omit policy, tax and oil-marketing-company decision events that can trigger discontinuous changes.'])
doc.add_heading('8.3 Future work', level=2)
bullets(['Replace estimated fleet, GDP, EV and tax histories with official Vahan, MoSPI and PPAC series as usable vintages become available.', 'Store dated source vintages and evaluate the model prospectively on newly released months.', 'Model price-change events separately using tax revisions, policy announcements and OMC pricing decisions rather than expecting continuous market regressions to anticipate steps.', 'Explore forecast combinations of seasonal drift and machine-learning models with calibrated probabilistic forecasts.', 'Extend the framework to diesel and to a state-level panel, where price and demand heterogeneity may be more informative.'])

doc.add_heading('9 Conclusion', level=1)
p('The completed BTP demonstrates that all-India monthly petrol demand can be forecast with low error over horizons up to one year when rigorous time ordering, benchmarks and a common holdout are used. The strongest test-window MAPE ranges from 1.48% to 1.88% at three to twelve months, and the hybrid fleet-times-intensity design performs close to direct learning at most horizons while preserving an interpretable decomposition. These findings support the practical value of a demand-first forecasting layer for supply planning and scenario analysis.')
p('The second-stage result is equally important. Demand forecasts do not significantly improve forecasts of Delhi retail petrol price, and persistence is the most reliable price model over the observed holdout. This is consistent with a target dominated by infrequent administered steps rather than a smooth market-clearing process. The report therefore closes with a qualified, evidence-based conclusion: demand forecasting is useful within the present data design; retail-price forecasting needs richer policy and tax-event information before it should be used for operational prediction.')

doc.add_heading('References', level=1)
refs=['P. Agrawal, India’s petroleum demand estimations and projections, Applied Economics, 2015.','K. Kanjilal and S. Ghosh, Revisiting income and price elasticity of gasoline demand in India, Empirical Economics, 2018.','PPAC, Consumption of Petroleum Products and Delhi retail selling price publications, Ministry of Petroleum and Natural Gas, Government of India.','RBI reference-rate archive; Federal Reserve Bank of St Louis FRED series EXINUS.','OECD Main Economic Indicators, India production of total industry, accessed through FRED.','R. J. Hyndman and A. B. Koehler, Another look at measures of forecast accuracy, International Journal of Forecasting, 2006.','F. X. Diebold and R. S. Mariano, Comparing predictive accuracy, Journal of Business and Economic Statistics, 1995.','L. Breiman, Random forests, Machine Learning, 2001.','T. Chen and C. Guestrin, XGBoost A scalable tree boosting system, KDD, 2016.','S. Hochreiter and J. Schmidhuber, Long short-term memory, Neural Computation, 1997.']
for i,r in enumerate(refs,1): p(f'[{i}] {r}')

path=OUT/'BTP_Petrol_Forecasting_End_Semester_Report.docx'
doc.core_properties.title='BTP End Semester Report Petrol Demand and Retail Price Forecasting'
doc.core_properties.author='Omesh Mehta and Ankit Chatterjee'
doc.save(path)
print(path)
