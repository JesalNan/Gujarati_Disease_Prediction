import streamlit as st
import re
import numpy as np
import pandas as pd
from stemmer import Stemmer
from difflib import SequenceMatcher
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
data = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')

st.title("Gujarati Disease Identification System")

# User input (multiple symptoms or diseases)
input_text = st.text_area("તમારા લક્ષણો અથવા રોગો (ગુજરાતીમાં) દાખલ કરો, માત્ર એક જ જગ્યા વડે અલગ પાડો")

flag = None  # Initialize flag

if input_text:
    input_text_list = [x.strip() for x in input_text.split(',')]  # Split input by commas into a list

    s1 = "રોગ"
    if any(text.startswith(s1) for text in input_text_list):
        flag = 1
        stemmer = Stemmer()
        diseases_dire = []

        for input_text in input_text_list:
            stemmed_text = stemmer.stem(input_text)
            stemmed_words = re.split(r'[;|,|\s]\s*', stemmed_text)

            for i in range(len(stemmed_words)):
                for col in data['રોગ']:
                    if (stemmed_words[i] == col and stemmed_words[i] != 'રોગ'):
                        diseases_dire.append(stemmed_words[i])

        # Check if any diseases were matched
        if diseases_dire:
            st.write("Matching diseases from the dataset: ", diseases_dire)
        else:
            st.write("No diseases were matched from your input.")

    else:
        flag = 0
        stemmer = Stemmer()
        symptoms_byuser = []

        for input_text in input_text_list: 
            input_text = input_text.replace("અને", ",")
            stemmed_text = stemmer.stem(input_text)
            stemmed_words = re.split(r'(;|,|\s)\s*', stemmed_text)

            # Load and process the POS tagged data into a different variable
            with open("guj_pos_tag.txt", mode='r', encoding='UTF-8') as f:
                pos_data = f.read()
            sentences = pos_data.split('\n')[1:]
            words = [s.split('\t')[1] for s in sentences]

            for i in range(len(sentences)):
                words[i] = re.sub(r'[^.A-Zઁ-૱\\,_-]', ' ', words[i])

            pairs = [word.split(" ") for word in words]
            tagged_guj_sentences = [(k, v) for pair in pairs for k, v in
                                    (pair[i].split("\\") for i in range(len(pair)) if len(pair[i].split("\\")) == 2)]

            vocab = [word for word, tag in tagged_guj_sentences]
            tags = [tag for word, tag in tagged_guj_sentences]
            stem_words = [stemmer.stem(v) for v in vocab]
            noun_words_intxt = dict(zip(stem_words, tags))

            # Convert to list of tuples (word, tag) to avoid errors
            noun_words_intxt = [(k, v) for k, v in noun_words_intxt.items()]

            compared_words = []

            for j in range(len(stemmed_words)):
                for i in range(len(noun_words_intxt)):
                    if len(noun_words_intxt[i]) == 2:  # Ensure we have a (word, tag) pair
                        if stemmed_words[j] == noun_words_intxt[i][0] and noun_words_intxt[i][1] in ['N_NN', 'RD_PUNC']:
                            compared_words.append(stemmed_words[j])

        # Check if any symptoms were matched
        if compared_words:
            st.write("Matched symptoms: ", compared_words)
        else:
            st.write("No symptoms were matched from your input.")


        # The rest of your logic for handling symptoms continues here...

        # Convert compared words to string
        def listToString(s):
            str1 = ""
            for ele in s:
                str1 = str1 + ele + " "
            return str1

        listnoun = listToString(compared_words)
        symptoms_byuser = re.split(r'[,]\s*', listnoun)
        symptoms_byuser = np.array(symptoms_byuser)
        for i in range(len(symptoms_byuser)):
            symptoms_byuser[i] = symptoms_byuser[i].strip()

        symptoms_byuser = symptoms_byuser.tolist()
        symptoms_byuser = np.array(symptoms_byuser)

        # Match symptoms with the dataset
        max_n = []
        symptoms = []

        for symptom_byuser in symptoms_byuser:
            maxn = 0
            matched_symptom = ""
            for col in data.columns:
                ratio = SequenceMatcher(None, col, symptom_byuser).ratio()
                if ratio > maxn:
                    maxn = ratio
                    matched_symptom = col
            max_n.append(maxn * 100)
            symptoms.append(matched_symptom)
            st.write(matched_symptom)
            st.write(f"Match confidence: {maxn * 100:.2f}%")

    # If flag is 0
    if flag == 0:
        # Making data frame
        data = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')
        i = 0
        a = []

        # Iterating the columns (symptoms)
        for col in data.columns:
            a.append(col)
            i += 1

        a.pop()  # Delete last column which is for diseases
        l = len(a)
        s = [0] * l  # Generate empty array s of size 132

        symptoms_word = symptoms
        for i in symptoms_word:
            s[a.index(i)] = 1

        s = np.array(s)
        s = s.reshape(-1, 1)
        s.shape
        s = s.T

        alldiseases = []
        for i in symptoms_word:
            for k in range(41):
                if data[i][k] == 1:
                    alldiseases.append(data['રોગ'][k])  # All the diseases of entered input


        # Count frequency of diseases
        def countfreq(alldiseases):
            freq_diseases = dict()
            for elem in alldiseases:
                if elem in freq_diseases:
                    freq_diseases[elem] += 1
                else:
                    freq_diseases[elem] = 1

            freq_diseases = {key: value for key, value in freq_diseases.items() if value >= len(symptoms_word)}
            return freq_diseases

        freq_diseases = countfreq(alldiseases)
        freq_diseases = list(freq_diseases.items())
        commondiseases = np.array(freq_diseases)

        data = pd.DataFrame(commondiseases)
        data = data[data.columns[:-1]]
        commondiseases = data.to_numpy()

        st.write()
        if len(commondiseases) != 0:
            st.write("તમને થઈ શકે તેવા રોગની સંભાવનાઓ : ")
            alldiseases = commondiseases
            st.write(alldiseases)
        else:
            x = np.array(alldiseases)
            alldiseases = np.unique(x)
            st.write("તમને થઈ શકે તેવા રોગની સંભાવનાઓ : ")
            st.write(alldiseases)

    # If flag is 0 again
    if flag == 0:
        data = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')
        disease = data.iloc[:, -1]
        len_disease = len(disease)

        len_alldisease = len(alldiseases)
        Number = []

        j = 0
        for i in range(len_disease):
            if j != len_alldisease:
                if alldiseases[j] == disease[i]:
                    Number.append(i)
                    j += 1
            i += 1

        feature_row = data.loc[Number, :]
        feature_row = feature_row.to_numpy()

        features = []
        for j in range(len_alldisease):
            if j != len_alldisease:
                for i in range(128):
                    if feature_row[j][i] == 1:
                        features.append(a[i])
                    i += 1

        for k in range(len(symptoms_word)):
            j = 0
            for j in features:
                if symptoms_word[k] == j:
                    features.remove(j)
            k += 1

        features = np.unique(features)

        if len(features) != 0:
            st.write("આ અન્ય લક્ષણો છે : ")
            st.write(features)
            st.write()
            st.write("તમારાથી સંબંધિત અન્ય કોઈ લક્ષણો કૃપા કરીને દાખલ કરો હા-1 , નાં-0, અટકાવવા માટે-stop")

        lst = []
        n = len(features)
        s = s.T

        # Assign unique keys to each input field to avoid duplicate Streamlit element IDs
        max_additional_symptoms = 5
        additional_symptoms_asked = 0

        for idx, m in enumerate(features):
            if additional_symptoms_asked < max_additional_symptoms:
                st.write(m)
                ele = st.text_input(f"Enter response for {m} (1 for yes, 0 for no, type 'stop' to finish):",
                                    key=f"input_{idx}")

                if ele == "stop":
                    break
                elif ele == "1":
                    s[a.index(m)] = 1
                elif ele == "0":
                    s[a.index(m)] = 0

                additional_symptoms_asked += 1
            else:
                break

    # Final predictions
    if flag == 0:
        s = s.T

        # Prepare the model
        labelencoder = LabelEncoder()
        data_temp = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')
        X = data_temp.iloc[:, :-1].values
        Y = data_temp.iloc[:, -1].values
        y = labelencoder.fit_transform(Y)

        classifier = RandomForestClassifier(n_estimators=100)
        classifier.fit(X, y)
        pr1 = classifier.predict(s)
        R1 = labelencoder.inverse_transform(pr1)

        # Predict disease
        data = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')
        disease_original = data.loc[data['રોગ'].isin(R1)]
        temp = disease_original.drop(columns=['રોગ'])
        disease_original = np.array(temp)
        s = np.array(s)

        count = 0
        total = 0

        for j in range(len(disease_original.T)):
            if disease_original.T[j] == 1:
                total += 1

        for i in range(len(disease_original.T)):
            if s.T[i] == disease_original.T[i] and disease_original.T[i] == 1:
                count += 1

        prp = (count / total) * 100 if total > 0 else 0
        st.write(f"આપેલા લક્ષણોના આધારે, નીચેના રોગોની સંભાવના છે: {R1[0]} છે: {prp:.2f}%")

    # Displaying additional details for the predicted disease
    if flag == 0:
        data2 = pd.read_excel("Gujarati_Dimensionality_Reduction.xlsx", engine='openpyxl')
        Y = data2[data2.columns[0]].values
        disease = Y.tolist()

        lendisease2 = len(disease)

        columnnum = []
        j = 0
        for i in range(lendisease2):
            if R1 == disease[i]:
                columnnum.append(i)

        disease_row = data2.loc[columnnum, :]
        disease_row = disease_row.to_numpy()

        if disease_row.size > 0:
            st.write(f"Predicted disease: {disease_row[0][0]}")  # Display disease name

            if st.button("Show Description"):
                st.write("Description: ", disease_row[0][1])

            if st.button("Show Symptoms"):
                st.write("Symptoms: ", disease_row[0][2])

            # if st.button("Show Home Remedies"):
            #     st.write("Home Remedies: ", disease_row[0][3])
            #
            # if st.button("Show Treatment"):
            #     st.write("Treatment: ", disease_row[0][4])
        else:
            st.write("નિદાનમાં રોગ માટે કોઈ વિગતો મળી નથી.")
