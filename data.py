# Small hand-labeled intent dataset - inspired by real conversational AI intent categories
data = [
    ("I want to book a flight to New York", "booking"),
    ("Can you help me reserve a table for two", "booking"),
    ("I'd like to schedule an appointment", "booking"),
    ("Book me a room for next Friday", "booking"),
    ("I need to make a reservation", "booking"),

    ("I want to cancel my order", "cancellation"),
    ("Please cancel my subscription", "cancellation"),
    ("I need to cancel my flight booking", "cancellation"),
    ("Cancel my appointment for tomorrow", "cancellation"),
    ("I don't want this order anymore, cancel it", "cancellation"),

    ("This product is terrible and broke immediately", "complaint"),
    ("I am very unhappy with the service I received", "complaint"),
    ("My order arrived damaged and no one is helping me", "complaint"),
    ("This is the worst experience I've had with your company", "complaint"),
    ("I want to file a complaint about my recent purchase", "complaint"),

    ("What is the status of my order", "status_check"),
    ("Can you tell me where my package is", "status_check"),
    ("Has my refund been processed yet", "status_check"),
    ("I want to check my booking status", "status_check"),
    ("Is my appointment still confirmed", "status_check"),

    ("Thank you so much for your help", "general_positive"),
    ("You've been really helpful, thanks", "general_positive"),
    ("Great service, I appreciate it", "general_positive"),
    ("That solved my problem, thank you", "general_positive"),
    ("Awesome, exactly what I needed", "general_positive"),
]

# Duplicate with slight structure variety to give the model a bit more to learn from
extra = [
    ("Book a hotel room for this weekend", "booking"),
    ("I would like to schedule a call with support", "booking"),
    ("Cancel my hotel reservation please", "cancellation"),
    ("I want to stop my subscription immediately", "cancellation"),
    ("The item I received is broken and I'm frustrated", "complaint"),
    ("Nobody has responded to my support ticket, this is unacceptable", "complaint"),
    ("Where is my delivery right now", "status_check"),
    ("Can you update me on my refund", "status_check"),
    ("Thanks a lot, you really helped me out", "general_positive"),
    ("I really appreciate the quick response", "general_positive"),
]

data = data + extra