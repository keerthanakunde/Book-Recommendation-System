
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Book Finder",
    page_icon="📚",
    layout="wide"
)

# Book dataset
books = [
    {
        "title": "Harry Potter",
        "author": "J.K. Rowling",
        "genre": "Fantasy Magic",
        "description": "A young wizard discovers magical powers.",
        "image": "https://covers.openlibrary.org/b/title/Harry%20Potter-M.jpg"
    },
    {
        "title": "The Hobbit",
        "author": "J.R.R. Tolkien",
        "genre": "Fantasy Adventure",
        "description": "A hobbit goes on an exciting adventure.",
        "image": "https://covers.openlibrary.org/b/title/The%20Hobbit-M.jpg"
    },
    {
        "title": "The Lord of the Rings",
        "author": "J.R.R. Tolkien",
        "genre": "Fantasy Adventure",
        "description": "A magical journey to destroy a powerful ring.",
        "image": "https://covers.openlibrary.org/b/title/The%20Lord%20of%20the%20Rings-M.jpg"
    },
    {
        "title": "Atomic Habits",
        "author": "James Clear",
        "genre": "Self Help",
        "description": "A book about building good habits.",
        "image": "https://covers.openlibrary.org/b/title/Atomic%20Habits-M.jpg"
    },
    {
        "title": "The Alchemist",
        "author": "Paulo Coelho",
        "genre": "Motivation",
        "description": "A young shepherd follows his dreams.",
        "image": "https://covers.openlibrary.org/b/title/The%20Alchemist-M.jpg"
    },
    {
        "title": "Rich Dad Poor Dad",
        "author": "Robert Kiyosaki",
        "genre": "Finance",
        "description": "A book about money and financial education.",
        "image": "https://covers.openlibrary.org/b/title/Rich%20Dad%20Poor%20Dad-M.jpg"
    }
]

df = pd.DataFrame(books)

# Machine learning
df["features"] = df["genre"] + " " + df["description"]

vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(df["features"])

similarity = cosine_similarity(matrix)


def recommend_books(book_name):
    index = df[df["title"] == book_name].index[0]

    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []

    for i, score in scores[1:4]:
        results.append((df.iloc[i], score))

    return results


# Website design
st.markdown(
    "<h1 style='text-align:center;'>📚 BOOK FINDER</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Discover your next favourite book</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("🔍 Find books you will love")

selected_book = st.selectbox(
    "Select your favourite book",
    df["title"].tolist()
)

if st.button("✨ Recommend Books", use_container_width=True):

    results = recommend_books(selected_book)

    st.subheader("Recommended For You")

    for book, score in results:

        col1, col2 = st.columns([1, 3])

        with col1:
            st.image(book["image"], width=130)

        with col2:
            st.markdown(f"### {book['title']}")
            st.write("**Author:**", book["author"])
            st.write("**Genre:**", book["genre"])
            st.write(book["description"])

            st.progress(float(score))
            st.caption(
                f"Content similarity: {score * 100:.1f}%"
            )

        st.divider()

st.caption("Built with Python | Pandas | Scikit-learn | Streamlit")
