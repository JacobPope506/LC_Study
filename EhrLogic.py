import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from rapidfuzz import process, fuzz

class EHRQuerier:
    """
    A class to handle loading, querying, and visualizing EHR data.
    This version incorporates detailed diagnosis classification, subtype breakdowns, and drug visualizations.
    """
    def __init__(self):
        """
        Initializes the EHRQuerier, setting up comprehensive diagnosis and subtype mappings.
        """
        self.df = None
        # This is the detailed classification dictionary from your AdvancedQuerier7.4.py
        self.diagnosis_categories = {
            'small cell carcinoma': ['small cell carcinoma','combined small cell carcinoma','combined small cell', 'oat cell','small cell'],
            'neuroendocrine carcinoma': ['neuroendocrine carcinoma', 'neuroendocrine', 'large cell neuroendocrine','combined large cell neuroendocrine'],
            'papilloma': ['papilloma', 'squamous cell papilloma', 'glandular papilloma','squamous cell papilloma nos'],
            'adenoma': ['adenoma', 'sclerosing pneumocytoma', 'alveolar adenoma','papillary adenoma', 'bronchiolar adenoma', 'mucinous cystadenoma','mucous gland adenoma'],
            'precursor lesions': ['atypical adenomatous hyperplasia', 'adenocarcinoma in situ','adenocarcinoma in situ nonmucinous', 'adenocarcinoma in situ mucinous','squamous cell carcinoma in situ', 'mild squamous dysplasia','severe squamous dysplasia'],
            'adenocarcinoma': ['adenocarcinoma', 'minimally invasive adenocarcinoma','invasive adenocarcinoma', 'lepidic predominant', 'acinar predominant','papillary predominant', 'micropapillary predominant','solid predominant with mucin production', 'invasive mucinous production','colloid', 'fetal', 'enteric', 'nonmucinous', 'mucinous','mixed mucinous', 'lepidic', 'acinar', 'papillary', 'micropapillary','solid predominant', 'bronchioloalveolar'],
            'squamous cell carcinoma': ['squamous cell carcinoma', 'squamous cell carcinoma nos','lymphoepithelial carcinoma', 'squamous', 'epidermoid'],
            'large cell carcinoma': ['large cell carcinoma', 'large cell', 'giant cell carcinoma','giant cell'],
            'adenosquamous carcinoma': ['adenosquamous carcinoma', 'adenosquamous'],
            'sarcomatoid carcinoma': ['sarcomatoid carcinoma', 'pleomorphic carcinoma','spindle cell carcinoma', 'pulmonary blastoma', 'carcinosarcoma','sarcomatoid', 'pleomorphic', 'spindle cell'],
            'carcinoid tumor': ['carcinoid tumor', 'carcinoid', 'typical carcinoid tumor','atypical carcinoid tumor', 'typical carcinoid', 'atypical carcinoid','carcinoid tumor nos'],
            'Non-Small Cell NOS': ['non-small cell','non-small cell lung cancer','non-small cell carcinoma']
        }
        self.all_cancer_types = [keyword for sublist in self.diagnosis_categories.values() for keyword in sublist]

        # Maps broad query terms to the specific subtypes that should be included in the filter.
        # The subtype strings MUST match the output of `categorize_diagnosis` (which uses .title()).
        self.broad_to_subtypes = {
            'adenocarcinoma': ['Lepidic Predominant', 'Acinar Predominant', 'Papillary Predominant', 'Micropapillary Predominant', 'Solid Predominant', 'Minimally Invasive Adenocarcinoma', 'Invasive Adenocarcinoma', 'Adenocarcinoma In Situ', 'Mucinous Adenocarcinoma', 'Colloid Adenocarcinoma', 'Fetal Adenocarcinoma', 'Enteric Adenocarcinoma', 'Adenocarcinoma'],
            'neuroendocrine carcinoma': ['Typical Carcinoid', 'Atypical Carcinoid', 'Neuroendocrine Carcinoma', 'Large Cell Neuroendocrine'],
            'sarcomatoid carcinoma': ['Pleomorphic Carcinoma', 'Giant Cell Carcinoma', 'Spindle Cell Carcinoma', 'Pulmonary Blastoma', 'Carcinosarcoma', 'Sarcomatoid Carcinoma'],
            'precursor lesions': ['Atypical Adenomatous Hyperplasia', 'Squamous Cell Carcinoma In Situ', 'Mild Squamous Dysplasia', 'Severe Squamous Dysplasia', 'Adenocarcinoma In Situ'],
            'carcinoid tumor': ['Typical Carcinoid', 'Atypical Carcinoid', 'Carcinoid Tumor']
        }


    def categorize_diagnosis(self, histology_desc):
        """
        Categorizes a diagnosis based on its histology description using multi-step logic.
        """
        if pd.isna(histology_desc):
            return "Non-LC Patient"
        
        histology_lower = str(histology_desc).lower()
        
        adenocarcinoma_subtypes = {
            'lepidic predominant': ['lepidic predominant', 'lepidic'], 'acinar predominant': ['acinar predominant', 'acinar'],
            'papillary predominant': ['papillary predominant'], 'micropapillary predominant': ['micropapillary predominant', 'micropapillary'],
            'solid predominant': ['solid predominant with mucin', 'solid predominant'], 'minimally invasive adenocarcinoma': ['minimally invasive adenocarcinoma', 'minimally invasive'],
            'invasive adenocarcinoma': ['invasive adenocarcinoma'], 'adenocarcinoma in situ': ['adenocarcinoma in situ', 'in situ'],
            'mucinous adenocarcinoma': ['mucinous adenocarcinoma', 'invasive mucinous'], 'colloid adenocarcinoma': ['colloid'],
            'fetal adenocarcinoma': ['fetal'], 'enteric adenocarcinoma': ['enteric']
        }
        for subtype, keywords in adenocarcinoma_subtypes.items():
            for keyword in keywords:
                if keyword in histology_lower: return subtype.title()

        carcinoid_subtypes = {'typical carcinoid': ['typical carcinoid'], 'atypical carcinoid': ['atypical carcinoid']}
        for subtype, keywords in carcinoid_subtypes.items():
            for keyword in keywords:
                if keyword in histology_lower: return subtype.title()

        sarcomatoid_subtypes = {
            'pleomorphic carcinoma': ['pleomorphic carcinoma', 'pleomorphic'], 'giant cell carcinoma': ['giant cell carcinoma', 'giant cell'],
            'spindle cell carcinoma': ['spindle cell carcinoma', 'spindle cell'], 'pulmonary blastoma': ['pulmonary blastoma', 'blastoma'],
            'carcinosarcoma': ['carcinosarcoma']
        }
        for subtype, keywords in sarcomatoid_subtypes.items():
            for keyword in keywords:
                if re.search(rf'\b{re.escape(keyword)}\b', histology_lower): return subtype.title()

        precursor_types = {
            'atypical adenomatous hyperplasia': ['atypical adenomatous hyperplasia'], 'squamous cell carcinoma in situ': ['squamous cell carcinoma in situ'],
            'mild squamous dysplasia': ['mild squamous dysplasia'], 'severe squamous dysplasia': ['severe squamous dysplasia']
        }
        for precursor, keywords in precursor_types.items():
            for keyword in keywords:
                if keyword in histology_lower: return precursor.title()
        
        for category in ['adenocarcinoma','squamous cell carcinoma','large cell carcinoma','adenosquamous carcinoma','sarcomatoid carcinoma','carcinoid tumor','neuroendocrine carcinoma','papilloma','adenoma','precursor lesions']:
            for keyword in self.diagnosis_categories.get(category,[]):
                if keyword.lower() in histology_lower: return category.title()
        
        for keyword in self.diagnosis_categories.get('Non-Small Cell NOS', []):
            if keyword in histology_lower: return 'Non-Small Cell NOS'
        
        for keyword in self.diagnosis_categories.get('small cell carcinoma',[]):
            if keyword in histology_lower: return 'Small Cell Carcinoma'
        
        return "Other/Unclassified"

    def load_file_web(self, filepath):
        """
        Loads an Excel file and preprocesses the data.
        """
        self.df = pd.read_excel(filepath)
        if 'Histology Description' in self.df.columns:
            self.df['Diagnosis_Category'] = self.df['Histology Description'].apply(self.categorize_diagnosis)
        if 'First Course of Treatment' in self.df.columns:
            self.df['Treatment_Set'] = self.df['First Course of Treatment'].apply(self.extract_treatments)
        if 'Name of Treatment Agents & Dose' in self.df.columns:
            self.df['Drugs_Details'] = self.df['Name of Treatment Agents & Dose'].apply(self.extract_drugs_and_doses)

    def extract_treatments(self, treatment_str):
        """
        Extracts a set of treatments from a string.
        """
        if pd.isna(treatment_str): return set()
        txt = treatment_str.lower().replace(" ", "")
        treatments = set()
        if "chemo" in txt: treatments.add("chemotherapy")
        if "immuno" in txt: treatments.add("immunotherapy")
        if "radiation" in txt: treatments.add("radiation therapy")
        if "surgery" in txt: treatments.add("surgery")
        return treatments

    def extract_drugs_and_doses(self, treatment_str):
        """
        Extracts drugs and doses using the robust logic from the Tkinter app.
        """
        if pd.isna(treatment_str): return []
        treatment_str = treatment_str.lower()
        known_drugs = ['abvd', 'abemaciclib', 'verzenois', 'abiraterone', 'zytiga', 'abraxane', 'abstral', 'acalabrutinib', 'actimorph', 'actinomycin d', 'actiq', 'adriamycin', 'afatinib', 'giotrif', 'afinitor', 'folfiri', 'aldara', 'alectinib', 'alecensa', 'alker an', 'alpelisib', 'fulvestrant', 'anastrazole', 'arimidex', 'apalutamide', 'ara c', 'aromasin', 'arsenic trioxide', 'tretinoin', 'asciminib', 'asparaginase', 'anastrozole', 'spectrila', 'erwinase', 'oncaspar', 'atezolizumab', 'bevacizumab', 'nab-paclitaxel', 'avelumab', 'axitinib', 'inlyta', 'azacitidine', 'vidaza', 'azacitidine tablets', 'onureg', 'beacopdac', 'beacopp', 'beam', 'belzutifan', 'welireg', 'bendamustine', 'levact', 'besponsa', 'bexarotene', 'targretin', 'bicalutamide', 'casodex', 'bleomycin', 'bep', 'blinatumomab', 'blincyto', 'bortezomib', 'velcade', 'vcd', 'bosulif', 'bosutinib', 'brentuximab', 'brigatinib', 'alunbrig', 'buserelin', 'suprefact', 'busulfan', 'cape-ox', 'capox', 'captem', 'cav chemotherapy', 'ccnu', 'chop', 'cpx351', 'cabazitaxel', 'jevtan a', 'cabometyx', 'cabozantinib capsules', 'cometriq', 'cabozantinib tablets', 'caelyx', 'campto', 'capecitabine', 'carbotaxol', 'carboplatin', 'carboplatin and etoposide', 'carboplatin and paclitaxel', 'carfilzomib and dexamethasone', 'carmustine', 'bcnu', 'cemiplimab', 'ceritinib', 'zykadia', 'cetuximab', 'erbitux', 'chlorambucil', 'leukeran', 'cisplatin', 'cisplatin and capecitabine', 'cisplatin and fluorouracil', '5fu', 'cisplatin, etoposide and ifosfamide', 'vip', 'cisplatin, fluorouracil (5fu) and trastuzumab', 'cladribine', 'columvi', 'crizotinib', 'xalkori', 'cyclophosphamide', 'cyclophosphamide, thalidomide and dexamethasone', 'ctd', 'cyprostat', 'cyproterone acetate', 'cytarabine', 'cytosine arabinoside', 'cytarabine into spinal fluid', 'intrathecal cytarabine', 'dhap', 'dtic', 'dabrafenib', 'tafinlar', 'dabrafenib and trametinib', 'dacarbazine', 'dacomitinib', 'dactinomycin', 'daratumumab', 'daratumumab, bortezomib, thalidomide and dexamethasone (dvtd)', 'daratumumab, lenalidomide and dexamethasone (drd)', 'darolutamide', 'nubeqa', 'darzalex', 'dasatinib', 'daunorubicin and cytarabine', 'daunorubicin, cytarabine and midostaurin', 'decapeptyl sr', 'degarelix', 'firmagon', 'denosumab injection', 'dexamethasone', 'diamorphine', 'docetaxel', 'taxotere', 'docetaxel, cisplatin and fluorouracil', 'tpf', 'dostarlimab', 'doxifos', 'doxorubicin', 'doxorubicin and ifosfamide', 'durogesic', 'durvalumab', 'imfinzi', 'etoposide and cisplatin', 'eshap', 'effentora', 'encorafenib and binimetinib', 'encorafenib and cetuximab', 'entrectinib', 'rozlytrek', 'enzalutamide', 'epcoritamab', 'tepkinly', 'epirubicin', 'epirubicin, cisplatin and capecitabine', 'ecx', 'epirubicin, oxaliplatin and fluorouracil', 'eof', 'eribulin', 'halaven', 'erlotinib', 'tarceva', 'etopophos', 'etoposide', 'everolimus', 'exemestane', 'flag', 'flag-ida', 'folfirinox', 'folfox', 'folfoxiri', 'faslodex', 'femara', 'fentanyl', 'fludara', 'fludarabine', 'fludarabine, cyclophosphamide and rituximab', 'fcr', 'fluorouracil', 'and mitomycin c', 'fluorouracil, leucovorin, oxaliplatin and docetaxel', 'flot', 'flutamide', 'folinic acid, fluorouracil and irinotecan', 'folfiri', 'fotivda', 'futibatinib', 'lytgobi', 'g-csf', 'gefitinib', 'iressa', 'gemcarbo', 'gemcitabine and carboplatin', 'gemtaxol', 'gemcitabine', 'gemcitabine and capecitabine', 'gemcap', 'gemcitabine and cisplatin', 'gemcitabine and nab-paclitaxel', 'gemcitabine and paclitaxel', 'gemtuzumab ozogamicin, daunorubicin and cytarabine', 'gemzar', 'gilteritinib', 'xospata', 'giotrif', 'gliadel', 'carmustine wafers', 'glivec', 'glofitamab', 'gonapeptyl depot', 'goserelin', 'zoladex', 'for breast cancer', 'goserelin for prostate cancer', 'granulocyte colony stimulating factor', 'halaven', 'herceptin', 'herzuma', 'hycamtin', 'hydrea', 'hydrocortisone', 'hydroxycarbamide', 'hydroxyurea', 'ice', 'ipe', 'ibandronic acid', 'bondronat', 'ibrance', 'ibrutinib', 'imbruvica', 'iclusig', 'idarubicin', 'ifosfamide', 'imatinib', 'imiquimod cream', 'inotuzumab ozogamicin', 'ipilimumab', 'yervoy', 'ipilimumab and nivolumab', 'ircap', 'irinotecan', 'irinotecan and capecitabine', 'xeliri', 'irinotecan de gramont', 'irinotecan modified de gramont', 'ivosidenib', 'tibsovo', 'ivosidenib and azacitidine', 'ixazomib, lenalidomide and dexamethasone', 'jevtana', 'kadcyla', 'keytruda', 'kimmtrak', 'kisqali', 'l-da', 'lanreotide', 'somatuline', 'larotrectinib', 'vitrakvi', 'lenalidomide', 'revlimid', 'lenvatinib', 'letrozole', 'leukeran', 'leuprorelin', 'leustat', 'levact', 'liposomal daunorubicin and cytarabine', 'vyxeos', 'litak', 'lomustine', 'loncastuximab tesirine', 'zynlonta', 'lonsurf', 'lorlatinib', 'lorviqua', 'lutrate', 'lynparza', 'lysodren', 'lytgobi', 'map', 'mmm', 'mst continus', 'mvac', 'mxl', 'mabthera', 'medroxyprogesterone acetate', 'provera', 'megace', 'megestrol acetate', 'melphalan', 'mepact', 'mercaptopurine', 'methotrexate', 'methotrexate, cytarabine, thiotepa and rituximab', 'matrix', 'methylprednisolone', 'midostaurin', 'rydapt', 'mifamurtide', 'mitomycin c', 'mitotane', 'mitoxana', 'mitoxantrone', 'mitoza ntrone', 'mobocertinib', 'exkivity', 'modified de gramont', 'morphgesic sr', 'morphine', 'navelbine', 'nelarabine', 'atriance', 'neratinib', 'nerlynx', 'nexavar', 'nilotinib', 'tasigna', 'nintedanib', 'nipent', 'niraparib', 'zejula', 'nivolumab', 'opdivo', 'nivolumab and relatlimab', 'opdualag', 'obinutuzumab', 'gazyvaro', 'octreotide', 'olaparib', 'ontruzant', 'onureg', 'oramorph', 'orgovyx', 'osimertinib', 'tagrisso', 'oxcap', 'oxaliplatin', 'oxaliplatin and capecitabine', 'xelox', 'paclitaxel', 'taxol', 'paclitaxel and carboplatin', 'pc', 'palbociclib', 'pamidronate disodium', 'panitumumab', 'vectibix', 'panobinostat, bortezomib and dexamethasone', 'pazopanib', 'votrient', 'peginterferon alfa 2a', 'pegylated liposomal doxorubicin', 'pembrolizumab', 'pemetrexed', 'alimta', 'pemetrexed and carboplatin', 'pemetrexed and cisplatin', 'pemigatinib', 'pentostatin', 'perjeta', 'pertuzumab', 'phesgo or trastuzumab and pertuzumab', 'polatuzumab vedotin, bendamustine and rituximab', 'pola-br', 'pomalidomide and dexamethasone', 'ponatinib', 'prednisolone', 'procarbazine', 'procarbazine, lomustine and vincristine', 'pcv', 'prolia', 'prostap', 'r-chop', 'r-cvp', 'r-dhap', 'r-eshap', 'r-gcvp', 'r-idelalisib', 'zydelig', 'rice', 'raloxifene', 'raltitrexed', 'tomudex', 'regorafenib', 'stivarga', 'relugolix', 'ribociclib', 'risedronate sodium', 'rituximab', 'rixathon', 'rubraca', 'rucaparib', 'ruxience', 'ruxolitinib', 'sacituzumab govitecan', 'trodelvy', 'selpercatinib', 'sevredol', 'sodium clodronate', 'loron', 'sorafenib', 'lumykras', 'steroids', 'streptozocin', 'zanosar', 'sunitinib', 'sutent', 'tc protocol', 'tip', 'talazoparib', 'talzeena', 'talimogene laherparepvec', 't-vec', 'tamoxifen', 'targretin', 'tebentafusp', 'tecentriq', 'teclistamab', 'temodal', 'temozolomide', 'tepadina', 'tepotinib', 'thiotepa', 'tivozanib', 'topotecan', 'trabectedin', 'yondelis', 'trastuzumab', 'trastuzumab and pertuzumab', 'trastuzumab deruxtecan', 'trastuzumab emtansine', 'treosulfan', 'trifluridine and tipiracil', 'truxima', 'tucatinib, trastuzumab and capecitabine', 'vdc/ie', 'vargatef', 'veip', 'velcade', 'vemurafenib', 'zelboraf', 'venetoclax', 'venclyxto', 'venetoclax and azacitidine', 'venetoclax and low dose cytarabine', 'vinblastine', 'vincristine', 'vinorelbine', 'votrient', 'welireg', 'xalkori', 'xeloda', 'xgeva', 'xospata', 'xtandi', 'zanubrutinib', 'brukinsa', 'zoladex', 'zoledronic acid', 'zometa', 'zomorph', 'zynlonta', 'zytiga']
        found = set()
        extracted = []
        lines = re.split(r'[\n\r]+', treatment_str)
        dose_regex = r'(\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:mg\/m2|mg|m2|ml|units?|iu|gy|cgy|g|patch|vial|tablet|tab|ampoule|cap))'
        
        for line in lines:
            matched_drugs = [drug for drug in known_drugs if drug in line]
            if not matched_drugs:
                fuzzy_match = process.extractOne(line, known_drugs, scorer=fuzz.token_set_ratio, score_cutoff=85)
                if fuzzy_match:
                    matched_drugs.append(fuzzy_match[0])

            for drug in set(matched_drugs):
                sig = (drug, line)
                if sig in found: continue
                found.add(sig)
                
                doses = re.findall(dose_regex, line)
                doses = [d.strip(" ,;.") for d in doses if d.strip()]
                dose_combined = " / ".join(doses) if doses else "dose unknown"
                
                if not re.search(r'\d+\s*/\s*\d+', dose_combined) and '//' not in dose_combined:
                    extracted.append({'drug': drug, 'dose': dose_combined})
        return extracted

    def parse_query(self, query):
        """
        Parses a natural language query to extract filter criteria.
        """
        query_lower = query.lower()
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        parsed_types = set()
        keyword_to_category = {kw.lower(): cat for cat, kws in self.diagnosis_categories.items() for kw in kws}
        for word in query_words:
            if word in self.diagnosis_categories:
                parsed_types.add(self.diagnosis_categories[word][0].title()) # Use a representative subtype
                continue
            match = process.extractOne(word, keyword_to_category.keys(), scorer=fuzz.ratio, score_cutoff=88)
            if match:
                category = keyword_to_category[match[0]]
                parsed_types.add(category.title())

        gender = "male" if "male" in query_lower else "female" if "female" in query_lower else None
        return list(parsed_types), gender, None, None, None, None, None

    def filter_data(self, types, gender, *_):
        """
        Filters the DataFrame based on parsed query criteria, expanding broad categories to their subtypes.
        """
        if self.df is None:
            return pd.DataFrame()
        
        df = self.df.copy()
        
        if types:
            final_filter_list = []
            types_lower = [t.lower() for t in types]

            # Map query terms to their broad category keys
            keyword_to_category_key = {keyword.lower(): category_key for category_key, keywords in self.diagnosis_categories.items() for keyword in keywords}
            
            broad_queries = set()
            for t in types_lower:
                if t in keyword_to_category_key:
                    broad_queries.add(keyword_to_category_key[t])
                else: # Handle direct subtype queries
                    final_filter_list.append(t)

            for bq in broad_queries:
                if bq in self.broad_to_subtypes:
                    final_filter_list.extend(self.broad_to_subtypes[bq])
                else:
                    final_filter_list.append(bq)

            # Use the expanded list to filter the 'Diagnosis_Category'
            final_filter_list_lower = [f.lower() for f in final_filter_list]
            df = df[df['Diagnosis_Category'].str.lower().isin(final_filter_list_lower)]
            
        if gender and 'Gender' in df.columns:
            df = df[df['Gender'].str.lower() == gender]
            
        return df

    def summarize_query_results(self, df):
        """
        Creates a text summary of the query results, showing detailed subtype counts.
        """
        if df.empty: return "No records found matching your query."
        summary = f"Found {len(df)} records\n"
        if 'Diagnosis_Category' in df.columns:
            summary += "\nDiagnosis counts:\n"
            summary += df['Diagnosis_Category'].value_counts().to_string()
            summary += "\n"
        return summary

    def create_summary_visualizations(self, df):
        """
        Generates a figure with multiple summary charts.
        """
        if df.empty:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'No data to display.', ha='center', va='center')
            plt.tight_layout()
            return fig

        fig, axes = plt.subplots(4, 2, figsize=(16, 20))
        axes = axes.flatten()
        chart_info = [
            ('Gender', 'Gender Distribution', 'skyblue'), ('Race', 'Race Distribution', 'coral'),
            ('Diagnosis_Category', 'Diagnosis Distribution', 'orchid'), ('Treatment_Set', 'Treatment Distribution', 'lightgreen'),
            ('Best Dominant Stage of Lung Cancer', 'Stage Distribution', 'gold'), ('Study Population Assignment', 'Study Population Distribution', 'lightcoral'),
            ('Smoking Status', 'Smoking Status Distribution', 'lightskyblue')
        ]
        plot_idx = 0
        for column, title, color in chart_info:
            if column not in df.columns or df[column].dropna().empty: continue
            ax = axes[plot_idx]
            if column == 'Treatment_Set':
                all_treatments = [t for ts in df[column].dropna() for t in ts]
                if not all_treatments: continue
                counts = pd.Series(all_treatments).value_counts()
            else:
                counts = df[column].value_counts()
            counts.plot(kind='bar', ax=ax, color=color)
            ax.set_title(title)
            ax.set_ylabel('Count')
            ax.tick_params(axis='x', rotation=45, labelsize=8)
            ax.bar_label(ax.containers[0], label_type='edge', fontsize=8)
            plot_idx += 1
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
        plt.tight_layout(pad=3.0)
        return fig

    def create_drug_visualizations(self, filtered_df):
        """
        Creates detailed drug and dosage visualizations for each parent cancer type.
        """
        if filtered_df.empty or 'Drugs_Details' not in filtered_df.columns:
            return []
        
        broad_to_subtypes = {
            'adenocarcinoma': ['adenocarcinoma', 'lepidic predominant', 'acinar predominant', 'papillary predominant', 'micropapillary predominant', 'solid predominant', 'minimally invasive adenocarcinoma', 'invasive adenocarcinoma', 'adenocarcinoma in situ', 'mucinous adenocarcinoma', 'colloid adenocarcinoma', 'fetal adenocarcinoma', 'enteric adenocarcinoma'],
            'neuroendocrine': ['typical carcinoid', 'atypical carcinoid', 'neuroendocrine carcinoma'],
            'sarcomatoid': ['pleomorphic carcinoma', 'giant cell carcinoma', 'spindle cell carcinoma', 'pulmonary blastoma', 'carcinosarcoma', 'sarcomatoid carcinoma'],
            'precursor types': ['atypical adenomatous hyperplasia', 'squamous cell carcinoma in situ', 'mild squamous dysplasia', 'severe squamous dysplasia', 'precursor lesions']
        }
        reverse_map = {subtype.lower(): parent for parent, subtypes in broad_to_subtypes.items() for subtype in subtypes}
        
        df = filtered_df.copy()
        df['Parent_Category'] = df['Diagnosis_Category'].apply(lambda x: reverse_map.get(x.lower(), x.lower()) if isinstance(x, str) else 'unknown')
        
        drug_figs = []
        for cancer_type in sorted(df['Parent_Category'].unique()):
            subset = df[df['Parent_Category'] == cancer_type]
            if subset.empty: continue
            
            extracted_rows = [item for _, row in subset.iterrows() for item in row.get('Drugs_Details', [])]
            if not extracted_rows: continue
            
            subset_drugs = pd.DataFrame(extracted_rows).groupby(['drug', 'dose']).size().reset_index(name='count')
            grouped = subset_drugs.groupby('drug')
            
            labels, counts, positions = [], [], []
            current_pos = 0
            for drug, group in grouped:
                labels.append(f"{drug.title()} (group)")
                counts.append(0)
                positions.append(current_pos)
                current_pos += 1
                for _, r in group.iterrows():
                    labels.append(f"  {r['dose']}")
                    counts.append(r['count'])
                    positions.append(current_pos)
                    current_pos += 1
                labels.append(""); counts.append(0); positions.append(current_pos); current_pos += 1
            
            fig, ax = plt.subplots(figsize=(12, max(4, len(labels) * 0.35)))
            ax.barh(positions, counts, height=0.7, color='c')
            ax.set_yticks(positions)
            ax.set_yticklabels(labels, fontsize=10)
            ax.invert_yaxis()
            ax.set_title(f'Drug & Dosage Distribution - {cancer_type.title()}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Patient Count', fontsize=12)
            ax.grid(axis='x', linestyle='--', alpha=0.6)
            
            for i, count in enumerate(counts):
                if count > 0:
                    ax.text(count + 0.1, positions[i], str(count), va='center', fontweight='bold')

            plt.tight_layout()
            drug_figs.append(fig)
            plt.close(fig)

        return drug_figs
