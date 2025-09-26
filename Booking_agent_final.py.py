import streamlit as st
import json
import os
from typing import Optional, List
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
import dateparser
import datetime
from pydantic import BaseModel, Field
from difflib import get_close_matches
import re
# import langchain_openai
# from langchain_openai import ChatOpenAI
# Initialize LLM
# llm = ChatOpenAI(model="gpt-4o-mini")
load_dotenv()
try:
    llm = ChatGroq(model="llama-3.1-8b-instant")
    
except Exception as e:
    st.warning("LLM initialization failed (ChatGroq). Using stub LLM.")
    class _StubResp:
        def __init__(self, content):
            self.content = content
    class _StubLLM:
        def invoke(self, prompt):
            return _StubResp("Okay.")
    llm = _StubLLM()

# File paths for data persistence
STAFF_FILE = "Staff.json"
SERVICES_FILE = "Services.json"
CUSTOMERS_FILE = "Customers.json"
BOOKINGS_FILE = "Bookings.json"

# Data loading and saving functions
def load_data(file_path, default=None):
    if default is None:
        default = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except Exception:
                return default
    else:
        with open(file_path, 'w', encoding='utf-8') as f: 
            json.dump(default, f, indent=4) 
        return default

def save_data(file_path, data):
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

# Initialize data
staff = load_data(STAFF_FILE, default=[])
services = load_data(SERVICES_FILE, default=[])
customers = load_data(CUSTOMERS_FILE, default=[])
bookings = load_data(BOOKINGS_FILE, default=[])

# Datetime format
DT_FORMAT = "%Y-%m-%d %H:%M"
def normalize_dt(obj):
    """Return '%Y-%m-%d %H:%M' string for a datetime or string input, or None."""
    if isinstance(obj, datetime.datetime):
        return obj.strftime(DT_FORMAT)
    if isinstance(obj, str):
        parsed = dateparser.parse(obj, settings={'PREFER_DATES_FROM': 'future'})
        if parsed and parsed > datetime.datetime.now():
            return parsed.strftime(DT_FORMAT)
    return None
import re
import datetime
import dateparser

DT_FORMAT = "%Y-%m-%d %H:%M"

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
# Intent model
class Intent(BaseModel):
    intent: str = Field(description="The user's intent: book, delete, update, greet, list_services, confirm, deny,suggest_alternative or other")
    customer_name: Optional[str] = Field(None, description="Customer's name")
    service: Optional[str] = Field(None, description="Service requested")
    time: Optional[str] = Field(None, description="Requested time")
    new_time: Optional[str] = Field(None, description="New time for update")
    booking_id: Optional[int] = Field(None, description="Booking ID for delete or update")

# State definition
class State(TypedDict):
    messages: List
    intent: str
    customer_name: str
    service: str
    requested_time: str
    new_time: str
    booking_id: int
    slot_available: bool
    assigned_staff: str
    slot_status: str
    pending_confirmation: bool
    pending_action: str
    original_time: Optional[str]
    preferred_staff: Optional[str]
    is_existing_customer: Optional[bool]
    booking_confirmed: bool

def intent_parser(state: State):
    """
    Use the LLM with a PydanticOutputParser to extract intent & parameters.
    Fallbacks to conservative defaults if LLM fails.
    """
    
    if not state.get("messages"):
        state["messages"] = []

    parser = PydanticOutputParser(pydantic_object=Intent)
    prompt = PromptTemplate(
        template="Based on the conversation history: {history}\nLast message: {message}\n"
                 "Extract the intent and parameters.\nIf the message is affirmation like 'yes', 'ok','okay' set intent = 'confirm'\n"
                 "If negation 'no', set intent = 'deny'\nIf greeting 'hi','hello', set intent = 'greet'\n"
                 "If asking for list, set intent = 'list_services'\nIf providing info after ask, keep intent 'book' and update parameters.\n"
                 "If the user asks for another option or a different time (e.g., 'suggest another time', 'any other slot', 'change the time'), set intent = 'suggest_alternative'.\n"
                 "{format_instructions}",
        input_variables=["history", "message"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    try:
        chain_input = {
            "history": "\n".join([m.content for m in state["messages"][-6:-1] if hasattr(m, "content")]),
            "message": state["messages"][-1].content if state["messages"] else ""
        }
        
        prompt_text = prompt.format(**chain_input)
        llm_resp = llm.invoke(prompt_text)
        
        raw_text = getattr(llm_resp, "content", str(llm_resp))
        
        parsed = parser.parse(raw_text)
    except Exception as e:
        
        text = state["messages"][-1].content.lower() if state.get("messages") else ""
        simple_intent = "other"
        if any(x in text for x in ["book", "appointment", "reserve"]):
            simple_intent = "book"
        elif any(x in text for x in ["yes", "confirm", "ok"]):
            simple_intent = "confirm"
        elif any(x in text for x in ["no", "don't", "dont"]):
            simple_intent = "deny"
        elif any(x in text for x in ["hi", "hello", "hey"]):
            simple_intent = "greet"
        elif any(x in text for x in ["list", "services", "what do you offer"]):
            simple_intent = "list_services"
        parsed = Intent(intent=simple_intent)

    
    state["intent"] = parsed.intent
    state["customer_name"] = parsed.customer_name or state.get("customer_name", "")
    state["service"] = parsed.service or state.get("service", "")
    if parsed.time:
        nt = normalize_dt(parsed.time)
        if nt:
            state["requested_time"] = nt
    if parsed.new_time:
        nt2 = normalize_dt(parsed.new_time)
        if nt2:
            state["new_time"] = nt2
    state["booking_id"] = parsed.booking_id or state.get("booking_id", 0)
    state["messages"].append(AIMessage(content=f"Intent parsed: {state['intent']}"))
    return state

def check_customer(state: State):
    """Check if customer exists in Customers.json and populate preferred_staff."""
    global customers
    customers = load_data(CUSTOMERS_FILE, default=[])
    name = state.get("customer_name") or ""
    if name:
        found = next((c for c in customers if c.get("name", "").lower() == name.lower()), None)
        if found:
            state["preferred_staff"] = found.get("preferred_staff", "")
            state["is_existing_customer"] = True
        else:
            state["preferred_staff"] = ""
            state["is_existing_customer"] = False
        state["messages"].append(AIMessage(content=f"Customer is {'existing' if state['is_existing_customer'] else 'new'}"))
    else:
        state["is_existing_customer"] = False
    return state
def check_slot(state: State):
    """
    Checks requested_time against staff schedule.
    If any staff for the service is free at that time, slot is available.
    """
    staff_list = load_data(STAFF_FILE, default=[])
    service_name = state.get("service", "").strip()
    requested = state.get("requested_time", "").strip()

    if not service_name or not requested:
        state["slot_status"] = "Please provide both service and time for booking."
        state["slot_available"] = False
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    # Normalize time
    parsed_time = normalize_dt(requested)
    if not parsed_time:
        state["slot_status"] = "Invalid time format."
        state["slot_available"] = False
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state
    state["requested_time"] = parsed_time

    # Find staff for this service
    available_staff = []
    for s in staff_list:
        if s.get("role", "").lower().startswith(service_name.lower()) or \
           s.get("s_id") == next((sv["s_id"] for sv in load_data(SERVICES_FILE, []) if sv["name"].lower() == service_name.lower()), None):
            schedule = s.get("schedule", [])
            if parsed_time not in schedule:
                available_staff.append(s)

    # Prioritize preferred staff
    preferred = state.get("preferred_staff")
    if preferred:
        preferred_staff = [s for s in available_staff if s["name"] == preferred]
        if preferred_staff:
            available_staff = preferred_staff

    if available_staff:
        assigned = available_staff[0]["name"]
        state["assigned_staff"] = assigned
        state["slot_available"] = True
        state["pending_confirmation"] = True
        state["pending_action"] = "confirm_booking"
        state["slot_status"] = f"Slot at {parsed_time} with {assigned} is available. Do you want to confirm?"
    else:
        state["slot_status"] = f"No staff available for {service_name} at {parsed_time}."
        state["slot_available"] = False
        state["assigned_staff"] = ""

    state["messages"].append(AIMessage(content=state["slot_status"]))
    return state

def assign_staff(state: State):
    """
    Assign the staff who is free at requested_time.
    Honors assigned_staff from check_slot.
    """
    staff_list = load_data(STAFF_FILE, default=[])
    requested = state.get("requested_time", "")
    service_name = state.get("service", "").strip()

    if not requested or not service_name:
        state["slot_status"] = "Missing requested time or service."
        state["assigned_staff"] = ""
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    if state.get("assigned_staff"):
        assigned = state["assigned_staff"]
        state["pending_confirmation"] = True
        state["pending_action"] = "confirm_booking"
        state["slot_status"] = f"Assigned staff: {assigned}. Do you want to confirm this booking?"
        state["messages"].append(AIMessage(content=state["slot_status"]))
        return state

    available_staff = []
    for s in staff_list:
        if s.get("role", "").lower().startswith(service_name.lower()) or \
           s.get("s_id") == next((sv["s_id"] for sv in load_data(SERVICES_FILE, []) if sv["name"].lower() == service_name.lower()), None):
            schedule = s.get("schedule", [])
            if requested not in schedule:
                available_staff.append(s)

    preferred = state.get("preferred_staff")
    if preferred:
        preferred_staff = [s for s in available_staff if s["name"] == preferred]
        if preferred_staff:
            available_staff = preferred_staff

    if available_staff:
        assigned = available_staff[0]["name"]
        state["assigned_staff"] = assigned
        state["pending_confirmation"] = True
        state["pending_action"] = "confirm_booking"
        state["slot_status"] = f"Assigned staff: {assigned}. Do you want to confirm this booking?"
    else:
        state["assigned_staff"] = ""
        state["slot_status"] = f"No staff available for {service_name} at {requested}."

    state["messages"].append(AIMessage(content=state["slot_status"]))
    return state

def add_booking(state: State):
    """
    Confirm booking: add to bookings.json, update staff schedule & customers.json.
    """
    global bookings, staff, customers
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])
    customers = load_data(CUSTOMERS_FILE, default=[])

    if not state.get("slot_available") or not state.get("assigned_staff"):
        state["messages"].append(AIMessage(content="❌ Cannot add booking - slot or staff missing."))
        return state

    customer_name = state.get("customer_name", "Unknown")
    service = state.get("service", "")
    requested_time = state.get("requested_time", "")
    assigned_staff = state.get("assigned_staff", "")

    # Update or create customer
    existing_customer = next((c for c in customers if c.get("name", "").lower() == customer_name.lower()), None)
    if existing_customer:
        if service and service not in existing_customer.get("preferences", []):
            existing_customer.setdefault("preferences", []).append(service)
    else:
        new_c_id = (max((c.get("c_id", 0) for c in customers), default=0) + 1)
        new_customer = {
            "c_id": new_c_id,
            "name": customer_name,
            "phone": state.get("phone", ""),
            "email": state.get("email", ""),
            "preferences": [service] if service else []
        }
        customers.append(new_customer)

    save_data(CUSTOMERS_FILE, customers)

    # Add booking
    new_b_id = (max((b.get("B_id", 0) for b in bookings), default=0) + 1)
    new_booking = {
        "B_id": new_b_id,
        "customer_name": customer_name,
        "service": service,
        "time": requested_time,
        "staff": assigned_staff
    }
    bookings.append(new_booking)
    save_data(BOOKINGS_FILE, bookings)

    # Update staff schedule
    for s in staff:
        if s.get("name") == assigned_staff:
            s_schedule = s.get("schedule", [])
            s_schedule.append(requested_time)
            s["schedule"] = s_schedule
            break
    save_data(STAFF_FILE, staff)

    # Update state
    state["booking_confirmed"] = True
    state["pending_confirmation"] = False
    state["pending_action"] = ""
    state["messages"].append(
        AIMessage(content=f"Booking confirmed ✅\nBooking ID: {new_b_id}\nService: {service}\nStaff: {assigned_staff}\nTime: {requested_time}")
    )
    return state

def delete_booking(state: State):
    """Delete a booking by ID or customer+time."""
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])

    target = None
    if state.get("booking_id"):
        target = next((b for b in bookings if b.get("B_id") == state["booking_id"]), None)
    else:
        name = state.get("customer_name", "")
        time = normalize_dt(state.get("requested_time", ""))
        target = next((b for b in bookings if b.get("customer_name", "").lower() == name.lower() and (not time or b.get("time") == time)), None)

    if not target:
        state["messages"].append(AIMessage(content="Booking not found."))
        return state

    bookings = [b for b in bookings if b != target]
    save_data(BOOKINGS_FILE, bookings)

    for s in staff:
        if s.get("name") == target["staff"]:
            if target["time"] in s.get("schedule", []):
                s["schedule"].remove(target["time"])
    save_data(STAFF_FILE, staff)

    state["messages"].append(AIMessage(content=f"✅ Booking {target['B_id']} deleted."))
    return state

def update_booking(state: State):
    """Update booking time (by ID or name+time)."""
    bookings = load_data(BOOKINGS_FILE, default=[])
    staff = load_data(STAFF_FILE, default=[])

    new_time = normalize_dt(state.get("new_time", ""))
    if not new_time:
        state["messages"].append(AIMessage(content="Invalid new time."))
        return state

    target = None
    if state.get("booking_id"):
        target = next((b for b in bookings if b.get("B_id") == state["booking_id"]), None)
    else:
        name = state.get("customer_name", "")
        old_time = normalize_dt(state.get("requested_time", ""))
        target = next((b for b in bookings if b["customer_name"].lower() == name.lower() and b["time"] == old_time), None)

    if not target:
        state["messages"].append(AIMessage(content="Booking not found for update."))
        return state

    old_time = target["time"]
    old_staff = target["staff"]

    state["requested_time"] = new_time
    state = assign_staff(state)
    if not state.get("assigned_staff"):
        state["messages"].append(AIMessage(content="No staff available at new time."))
        return state

    target["time"] = new_time
    target["staff"] = state["assigned_staff"]

    for s in staff:
        sched = s.get("schedule", [])
        if s["name"] == old_staff and old_time in sched:
            sched.remove(old_time)
        if s["name"] == state["assigned_staff"]:
            sched.append(new_time)
        s["schedule"] = sched
    save_data(STAFF_FILE, staff)
    save_data(BOOKINGS_FILE, bookings)

    state["messages"].append(AIMessage(content=f"✅ Booking {target['B_id']} updated to {new_time} with {state['assigned_staff']}"))
    return state

def generate_response(state: State):
    """
    Produce a user-friendly response based on the current state.
    """
    services = load_data(SERVICES_FILE, default=[])
    services_list = [s.get("name", "") for s in services]

    response_text = ""
    intent = state.get("intent")
    pending_action = state.get("pending_action")
    booking_confirmed = state.get("booking_confirmed")
    customer_name = state.get("customer_name", "")
    service = state.get("service", "")
    requested_time = state.get("requested_time", "")
    assigned_staff = state.get("assigned_staff", "")
    slot_status = state.get("slot_status", "")

    if intent in ["greet", "list_services"]:
        response_text = f"Hi, welcome! What service are you looking for?\nAvailable services: {', '.join(services_list)}"
    elif intent == "book":
        if not service or service not in services_list:
            response_text = f"Please select a valid service. Available services: {', '.join(services_list)}"
        elif not requested_time:
            response_text = f"What date and time would you like for your {service}?"
        elif not customer_name:
            response_text = "Great! Can I have your name for the booking?"
        elif state.get("pending_confirmation") and pending_action == "confirm_booking":
            response_text = f"Can I book for {customer_name}? Service: {service}, Staff: {assigned_staff}, Time: {requested_time}?"
        elif booking_confirmed:
            response_text = f"Confirmed booking for {customer_name}\nService: {service}\nStaff: {assigned_staff}\nTime: {requested_time}"
            state["booking_confirmed"] = False
        elif slot_status:
            response_text = slot_status
        else:
            response_text = "It seems we couldn't process your booking. Please try again."
    elif intent == "delete":
        response_text = slot_status or "Please provide the booking ID or customer name and time to delete."
    elif intent == "update":
        response_text = slot_status or "Please provide the booking ID or customer name and new time to update."
    else:
        response_text = slot_status or "Okay, how can I help?"

    state["messages"].append(AIMessage(content=response_text))
    return state

def route_intent(state: State):
    """
    Determine the next node based on the user's intent and any pending confirmations.
    """
    if state.get("pending_confirmation"):
        if state.get("intent") == "confirm":
            if state.get("pending_action") == "confirm_time":
                state["pending_confirmation"] = False
                state["pending_action"] = ""
                return "assign_staff"
            elif state.get("pending_action") == "confirm_booking":
                state["pending_confirmation"] = False
                state["pending_action"] = ""
                return "add_booking"
        elif state.get("intent") == "deny":
            state["pending_confirmation"] = False
            state["pending_action"] = ""
            if state.get("original_time"):
                state["requested_time"] = state["original_time"]
                state["original_time"] = None
            return "generate_response"

    intent = state.get("intent")
    if intent == "book":
        return "check_customer"
    elif intent == "delete":
        return "delete_booking"
    elif intent == "update":
        return "update_booking"
    elif intent in ["greet", "list_services"]:
        return "generate_response"
    else:
        return "generate_response"

def route_after_customer(state: State):
    """
    After checking customer, route to check_slot if we have name, service, and time.
    """
    services_list = [s.get("name", "") for s in load_data(SERVICES_FILE, default=[])]
    if not state.get("customer_name") or not state.get("service") or state.get("service") not in services_list:
        return "generate_response"
    return "check_slot"

# Build and compile the graph
graph_builder = StateGraph(State)
graph_builder.add_node("intent_parser", intent_parser)
graph_builder.add_node("check_customer", check_customer)
graph_builder.add_node("check_slot", check_slot)
graph_builder.add_node("assign_staff", assign_staff)
graph_builder.add_node("add_booking", add_booking)
graph_builder.add_node("delete_booking", delete_booking)
graph_builder.add_node("update_booking", update_booking)
graph_builder.add_node("generate_response", generate_response)

graph_builder.add_edge(START, "intent_parser")
graph_builder.add_conditional_edges(
    "intent_parser",
    route_intent,
    {
        "check_customer": "check_customer",
        "delete_booking": "delete_booking",
        "update_booking": "update_booking",
        "generate_response": "generate_response",
        "assign_staff": "assign_staff",
        "add_booking": "add_booking"
    }
)
graph_builder.add_conditional_edges(
    "check_customer",
    route_after_customer,
    {
        "generate_response": "generate_response",
        "check_slot": "check_slot"
    }
)
graph_builder.add_edge("check_slot", "assign_staff")
graph_builder.add_edge("assign_staff", "generate_response")
graph_builder.add_edge("add_booking", "generate_response")
graph_builder.add_edge("delete_booking", "generate_response")
graph_builder.add_edge("update_booking", "generate_response")
graph_builder.add_edge("generate_response", END)

compiled_graph = graph_builder.compile()

# Streamlit UI
st.title("AI Booking Agent (Streamlit Prototype)")

if "chat_state" not in st.session_state:
    st.session_state.chat_state = {
        "messages": [],
        "intent": "",
        "customer_name": "",
        "service": "",
        "requested_time": "",
        "new_time": "",
        "booking_id": 0,
        "slot_available": False,
        "assigned_staff": "",
        "slot_status": "",
        "pending_confirmation": False,
        "pending_action": "",
        "original_time": None,
        "preferred_staff": None,
        "is_existing_customer": None,
        "booking_confirmed": False
    }

msg = st.text_area("Enter your message:", key="msg_input", height=120)
submit = st.button("Submit")

if submit and msg.strip():
    st.session_state.chat_state["messages"].append(HumanMessage(content=msg.strip()))
    try:
        result = compiled_graph.invoke(st.session_state.chat_state)
        st.session_state.chat_state = result
        bot_response = result["messages"][-1].content
        st.subheader("Chatbot Response")
        st.write(bot_response)
    except Exception as e:
        st.error(f"Error during graph invocation: {e}")

if st.session_state.chat_state.get("messages"):
    st.subheader("Chat History")
    for m in st.session_state.chat_state["messages"]:
        with st.chat_message("user" if isinstance(m, HumanMessage) else "assistant"):
            st.markdown(m.content)