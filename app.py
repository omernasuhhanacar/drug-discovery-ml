import streamlit as st
import pandas as pd
import numpy as np
import pickle
from rdkit import Chem
from rdkit.Chem import AllChem

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="İlaç Keşif Uygulaması", layout="wide")

# --- BAŞLIK VE AÇIKLAMA ---
st.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcT6XcfzN5a4K0K9C9oXQzXqZ5X6X9X9X9X9X9&s", width=100) # Logo (Temsili)
st.title("💊 Asetilkolinesteraz İnhibitörü Tahminleyicisi")
st.markdown("""
Bu uygulama, **Yapay Zeka (Random Forest)** kullanarak moleküllerin biyolojik aktivitesini (pIC50) tahmin eder.
Alzheimer ilacı keşfi için geliştirilmiştir.
""")

# --- YAN MENÜ (INPUT) ---
st.sidebar.header('Molekül Yükle')
uploaded_file = st.sidebar.file_uploader("SMILES listesi içeren CSV dosyanızı yükleyin", type=['csv', 'txt'])

# --- YARDIMCI FONKSİYONLAR ---

# 1. Parmak İzi Hesaplama (Eğitimdekiyle AYNI olmalı)
def compute_fingerprint(smiles_list):
    try:
        fingerprints = []
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                fingerprints.append(np.array(fp))
            else:
                st.warning(f"Geçersiz SMILES atlandı: {smiles}")
        return np.array(fingerprints)
    except Exception as e:
        st.error(f"Parmak izi hesaplanırken hata oluştu: {e}")
        return None

# --- ANA AKIŞ ---

if uploaded_file is not None:
    # 1. Dosyayı Oku
    input_df = pd.read_csv(uploaded_file)
    st.write("**Girdiğiniz Moleküller:**")
    st.write(input_df.head())

    if 'canonical_smiles' in input_df.columns:
        # 2. Parmak İzlerini Hesapla
        with st.spinner('Moleküler parmak izleri hesaplanıyor...'):
            X = compute_fingerprint(input_df['canonical_smiles'])
        
        if X is not None and len(X) > 0:
            # 3. Modeli Yükle (Dosya adının doğru olduğundan emin ol)
            try:
                load_model = pickle.load(open('acetylcholinesterase_model.pkl', 'rb'))
                
                # 4. Tahmin Yap
                prediction = load_model.predict(X)
                
                # 5. Sonuçları Göster
                st.subheader('🎯 Tahmin Sonuçları (pIC50)')
                st.write('Yüksek pIC50 değeri, molekülün daha etkili olduğu anlamına gelir.')
                
                output_df = pd.DataFrame({
                    'Molekül_SMILES': input_df['canonical_smiles'],
                    'Tahmin_Edilen_pIC50': prediction
                })
                
                # Renklendirme (Etkili olanları yeşil yapalım)
                def highlight_active(val):
                    color = 'green' if val > 6 else 'black'
                    return f'color: {color}; font-weight: bold'

                st.dataframe(output_df.style.applymap(highlight_active, subset=['Tahmin_Edilen_pIC50']))
                
                # İndirme Butonu
                csv = output_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Sonuçları İndir (CSV)",
                    csv,
                    "tahmin_sonuclari.csv",
                    "text/csv",
                    key='download-csv'
                )
            except FileNotFoundError:
                st.error("Model dosyası (acetylcholinesterase_model.pkl) bulunamadı! Lütfen dosyanın app.py ile aynı klasörde olduğundan emin olun.")
        else:
            st.error("Hiçbir geçerli parmak izi oluşturulamadı.")
    else:
        st.error("HATA: Yüklediğiniz dosyada 'canonical_smiles' adında bir sütun olmalı.")

else:
    st.info('👈 Lütfen sol menüden bir dosya yükleyin veya örnek veri bekleyin.')