This project use python project 3.11.3
The rest of package version is following:
1. Pandas-2.3.1
2. Numpy-2.0.1
3. Matplotlab-3.10.0
4. Seaborn-0.13.2
5. Scikit-learn-1.7.1
6. XGboost-3.0.1
7. Lifelines-0.30.0
8. Networkx-3.4.2
9. Missingno-0.5.2

If using anaconda import required environment package, see package in the text file data.yaml file
Data processing variables in the project are the following:
time: The time from the start of treatment to the occurrence of an event (e.g., disease progression or death), usually in days.
trt: Treatment group number, indicating the different treatment regimens the patient received.
age: The patient's age.
wtkg: Patient's weight in kilograms.
hemo: History of hemophilia, with 0 indicating no and 1 indicating yes.
homo: homosexual behavior, 0 is no, 1 is yes.
drugs: Use of intravenous drugs, 0 is no, 1 is yes.
karnof: Karnofsky Functional Status Score, which measures the patient's general health and daily functioning.
oprior: presence of prior antiretroviral therapy, 0 is no, 1 is yes.
z30: Change in CD4 cell count within 30 days of treatment initiation.
zprior: presence of a history of prior zidovudine (Zidovudine) treatment.
preanti: number of months on antiretroviral therapy prior to study entry.
race: race, may be numerically coded to indicate different racial groups.
gender: sex, 0 may indicate female, 1 may indicate male.
str2: second stratification variable, used for stratification during randomization.
strat: Stratification variable used to ensure balance between treatment groups during randomization.
symptom: presence or absence of symptoms, with 0 indicating no symptoms and 1 indicating symptoms.
treat: whether to accept the treatment, 0 means not accepting, 1 means accepting.
offtrt: whether to stop treatment, 0 means not stopped, 1 means stopped.
cd40: baseline CD4 cell count.
cd420: CD4 cell count after 20 weeks.
cd80: Baseline CD8 cell count.
cd820: CD8 cell count at 20 weeks.
label: The ending label, which usually indicates the primary outcome of the study, such as progression to AIDS or death.
This project outputs including picture and files are stored in a folder called result