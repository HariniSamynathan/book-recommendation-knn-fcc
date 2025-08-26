# Cell 1: Import libraries
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

# Cell 2: Load dataset (assuming already imported in Colab)
# If running locally, you may need to read from CSV:
# books = pd.read_csv('books.csv')
# ratings = pd.read_csv('ratings.csv')
# users = pd.read_csv('users.csv')

# For FCC, dataset is assumed to be available as 'books' and 'ratings'

# Cell 3: Data preprocessing

# Remove users with less than 200 ratings
user_counts = ratings['User-ID'].value_counts()
active_users = user_counts[user_counts >= 200].index
ratings_filtered = ratings[ratings['User-ID'].isin(active_users)]

# Remove books with less than 100 ratings
book_counts = ratings_filtered['ISBN'].value_counts()
popular_books = book_counts[book_counts >= 100].index
ratings_filtered = ratings_filtered[ratings_filtered['ISBN'].isin(popular_books)]

# Create a pivot table: rows = books, columns = users
book_user_matrix = ratings_filtered.pivot_table(
    index='Book-Title', 
    columns='User-ID', 
    values='Book-Rating', 
    fill_value=0
)

# Optional: scale ratings to 0-1 for KNN
scaler = MinMaxScaler()
book_user_matrix_scaled = scaler.fit_transform(book_user_matrix)

# Cell 4: Fit KNN model
knn_model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=6)
knn_model.fit(book_user_matrix_scaled)

# Cell 5: Recommendation function
def get_recommends(book_title):
    if book_title not in book_user_matrix.index:
        return [book_title, []]
    
    book_idx = book_user_matrix.index.get_loc(book_title)
    distances, indices = knn_model.kneighbors(
        book_user_matrix_scaled[book_idx].reshape(1, -1)
    )
    
    recommendations = []
    for i, idx in enumerate(indices[0][1:]):  # skip first (itself)
        recommended_book = book_user_matrix.index[idx]
        distance = distances[0][i+1]
        recommendations.append([recommended_book, distance])
    
    return [book_title, recommendations]

# Cell 6: Test
example = get_recommends("The Queen of the Damned (Vampire Chronicles (Paperback))")
print(example)
