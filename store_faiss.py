import faiss
import numpy as np
import pickle

def build_faiss_index(embeddings,save_path='faiss_index'):
    """
    Docstring for build_faiss_index
    
    :param embeddings: Description
    :param save_path: Description
    """
    dim = embeddings.shape[1]
    print(f"Building FAISS index with {embeddings.shape[0]} embeddings of dimension {dim}")
    # use a simple flat L2 index
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))
    #save  FAISS index
    faiss.write_index(index, f"{save_path}.index")
    print(f"FAISS index saved to {save_path}.index")
    return index
def save_metadata(text_chunks,save_path='faiss_metadata.pkl'):
    """
    Saves the mapping of vector positions to text chunks
    
    :param metadata: Description
    :param save_path: Description
    """
    with open(save_path, 'wb') as f:
        pickle.dump(text_chunks, f)
    print(f"Metadata saved to {save_path}")
    