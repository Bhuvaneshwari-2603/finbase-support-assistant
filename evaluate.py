"""Retrieval eval: Hit@5 and MRR. A hit needs the right PDF AND the expected value."""
from rag import Index
Q = [("What is the minimum fixed deposit amount?",1,"1,000"),
("What is the FD interest rate for senior citizens for 1 year?",1,"8.00"),
("What is the UPI limit after resetting my PIN?",2,"5,000"),
("When is a failed UPI transaction reversed?",2,"T+"),
("What is the Neo credit card cashback?",3,"1.0%"),
("What is the savings account interest rate?",4,"%"),
("What is the foreclosure charge before 24 months?",5,"3%"),
("What is the foreclosure charge after 24 months?",5,"1.5%"),
("Which documents are accepted for KYC?",6,"PAN"),
("What are the requirements for Video KYC?",6,"Video")]
ix = Index(); rr = []
for q, n, value in Q:
    rank = next((r for r, h in enumerate(ix.search(q), 1)
                 if h["source"] == f"sample_{n}.pdf" and value in h["text"]), 0)
    rr.append(1 / rank if rank else 0); print(rank or "MISS", q)
print(f"chunks={len(ix.chunks)} Hit@5={sum(map(bool,rr))/len(Q):.2f} MRR={sum(rr)/len(Q):.2f}")
