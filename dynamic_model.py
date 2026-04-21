import random
import pandas as pd
import numpy as np
from collections import Counter
from math import log2

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.feature_selection import mutual_info_classif

def conditional_probability(df, nextQ, true_label, max_value, loss):

    """
    Compute lower and upper stopping thresholds based on conditional probabilities.

    Parameters:
    df         : pandas DataFrame with patient answers and labels
    nextQ      : name of the next question/feature
    true_label : column name of the ground truth label (0/1)
    max_value  : maximum possible item score value, example: in PHQ-9 this =3, in PSS-14 this=4
    loss       : list/tuple of loss thresholds [loss_negative, loss_positive]

    Returns:
    lower_th, upper_th : thresholds for stopping decision
    """

    #create frequency table 
    ct = pd.crosstab(df[nextQ], df[true_label], normalize='columns')
    col = ct.columns
    ct_np = ct.values
    upper_sum = 0.0
    lower_sum = 0.0
    upper_th = None
    lower_th = None
    n =len(col)

    # Case: both positive and negative classes exist
    if n==2:

        # Find upper threshold from positive class distribution
        for i in range(len(ct_np)-1, -1, -1):
            upper_sum += ct_np[i, 0]
            if upper_sum > loss[0]:
                upper_th = i  
                break
        
        # Find lower threshold from negative class distribution        
        for i in range(len(ct_np)): 
            lower_sum += ct_np[i, 1]
            if lower_sum > loss[1]:
                lower_th = i  
                break  
                
    # Case: only one class exists in data
    if n==1:
        if col==0:
            lower_th= max_value
            upper_th= 0
        else:
            lower_th= 0
            upper_th= 0

    return lower_th, upper_th
    

def knn(df, prior_ans, restQ, q_nr, true_label, k):
    """
    Predict future thresholds using KNN regression.

    Parameters:
    df         : dataset excluding current patient
    prior_ans  : patient's answers so far
    restQ      : remaining question columns
    q_nr       : current question index
    true_label : label column name
    k          : number of neighbors in KNN

    Returns:
    l_th, u_th : predicted lower and upper thresholds
    """
    
    prior_ans = np.array(prior_ans).reshape(1, -1)

    # Split dataset by label
    X_ND= df[df[true_label]==0].iloc[:, 1:q_nr].values
    y_ND= df[df[true_label]==0].loc[:, restQ].values
    X_D= df[df[true_label]==1].iloc[:, 1:q_nr].values
    y_D= df[df[true_label]==1].loc[:, restQ].values 

    # Train KNN for negative class
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_ND, y_ND)
    l_th= knn.predict(prior_ans)

    # Train KNN for positive class
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_D, y_D)
    u_th= knn.predict(prior_ans)
    
    return l_th, u_th

def mutual_info(df, items, true_label):
    """
    Compute mutual information between features and the label.

    Parameters:
    df         : dataset
    items      : list of feature names
    true_label : label column

    Returns:
    features sorted by descending mutual information
    """
    info = mutual_info_classif(df[items], df[true_label])
    info_df = pd.DataFrame({'Feature': items,'Mutual_Info': info})
    info_df = info_df.sort_values(by='Mutual_Info', ascending=False)
    
    return list(info_df['Feature'].values)

def screenPatient(data, pid, earlyStop, start_n, start_p, items, true_label, test_th, max_value, loss, k):
    """
    Simulate adaptive questioning for one patient.

    Parameters:
    data        : full dataset
    pid         : patient ID
    earlyStop   : number of consecutive zeros to stop early
    start_n     : min questions before negative decision allowed
    start_p     : min questions before positive decision allowed
    items       : ordered list of questions
    true_label  : label column name
    test_th     : final decision threshold if no early stop
    max_value   : maximum answer value
    loss        : loss thresholds for conditional probability
    k           : KNN neighbors

    Returns:
    prediction, number of questions asked, threshold history lists
    """
    patAns =  data[data.index==pid]
    cum_ans= 0
    zeroCtr=0
    lower_th=0
    upper_th=0
    lowerTH_list = [] 
    upperTH_list = [] 

    # Remove patient from training data
    data = data[data.index!=pid]
    knn_df = data.copy()
    knn_active = 0

    for q_nr in range(1, len(items)+1):
        nextQ = items[q_nr-1]
        cum_ans += patAns[nextQ].values[0]

        if knn_active ==0:
            if len(data)==0:
                # switch to KNN
                prior_ans=patAns.values[0][1:q_nr]
                restQ=items[q_nr-1:]
                knn_l,knn_u=knn(knn_df, prior_ans, restQ, q_nr, true_label, k)
                knn_active=1
                th_position=0
                l_th=knn_l[0, th_position]
                u_th=knn_u[0, th_position]
                th_position+=1
            else:
                l_th, u_th = conditional_probability(data, nextQ, true_label, max_value, loss)

        else:
            #already in KNN
            l_th=knn_l[0, th_position]
            u_th=knn_u[0, th_position]
            th_position+=1

        lowerTH_list.append(l_th)
        upperTH_list.append(u_th)
        lower_th+=l_th
        upper_th+=u_th

        # Negative early stop
        if start_n <= q_nr:
            if (cum_ans<=lower_th):        
                return 0, q_nr,lowerTH_list,upperTH_list
        # Positive early stop
        if start_p < q_nr:
            if (cum_ans>upper_th):        
                return 1, q_nr,lowerTH_list,upperTH_list
        # Early stop if too many zeros    
        if (patAns[items[q_nr-1]].values[0]==0):
            zeroCtr+=1;
            if (zeroCtr==earlyStop):
                return 0,q_nr,lowerTH_list,upperTH_list
        
        # Filter dataset to match patient answers        
        if len(data) != 0:
            data=data[data[items[q_nr-1]]==patAns[items[q_nr-1]].values[0]]

    if cum_ans < test_th:
        return 0, q_nr,lowerTH_list,upperTH_list
    else:
        return 1, q_nr,lowerTH_list,upperTH_list
   


def estimate_cmi_given_z(subset, x_col, y_col, z_col, z_val):
    """
    Estimate Conditional Mutual Information CMI(X;Y|Z).

    Parameters:
    subset : dataset
    x_col  : list of candidate feature columns
    y_col  : target label column
    z_col  : conditioning feature columns
    z_val  : specific values for conditioning features

    Returns:
    list of CMI values for each x_col
    """

    for i in range(len(z_val)):
        # Filter data where Z == z_val
        subset = subset[subset[z_col[i]] == z_val[i]]

            
    total = len(subset)
    if total == 0: 
        return [0.0] * len(x_col) # No data for this Z
    
   
    cmi_list = []
    for i in range(len(x_col)):
        # Count joint occurrences
        joint_xy = Counter(zip(subset[x_col[i]], subset[y_col]))
        marginal_x = Counter(subset[x_col[i]])
        marginal_y = Counter(subset[y_col])
    
        cmi = 0.0
        for (x, y), joint_count in joint_xy.items():
            p_xy = joint_count / total
            p_x = marginal_x[x] / total
            p_y = marginal_y[y] / total
            if p_x > 0 and p_y > 0 and p_xy > 0:
                cmi += p_xy * log2(p_xy / (p_x * p_y))

        cmi_list.append(cmi)

    return cmi_list

    
def reduced_cmi(data, items, true_label):
    """
    Compute reduced conditional mutual information ordering per patient.

    Returns:
    DataFrame with CMI-based question ordering for unique answer patterns.
    """
    
    no_dup_df = pd.DataFrame(columns = items + ['cmi_values', 'orderByValue', 'N'])
    count_progress=0

    for i in data.index:
        count_progress+=1
        print(f"Progress: {round((count_progress/len(data))*100, 2)}%", end="\r")
        ans = data.loc[i, items]
        
        # Check if answer pattern already exists
        if (ans == no_dup_df.loc[:, items]).all(axis=1).any():
            ind = no_dup_df.index[(ans == no_dup_df.loc[:, items]).all(axis=1)]
            no_dup_df.loc[ind, 'N'] += 1
        else:
            keys = items.copy()
            final_dictcmi = {key: None for key in keys}
            df = data[data.index!=i]
            # find the first important item using simple mutual information    
            firstItem = mutual_info(df, keys, true_label)[0]
            final_dictcmi[firstItem] = 1
            keys.remove(firstItem)
            previousItems = [firstItem]
            previousItems_val = [ans[firstItem]]
            j =len(keys)

            # Iteratively add features via CMI
            for _ in range(j):
                cmi_values= estimate_cmi_given_z(df, x_col=keys, y_col=true_label, z_col=previousItems, z_val=previousItems_val)
                max_cmi = max(cmi_values)
                if max_cmi==0:
                    max_key=mutual_info(df, keys, true_label)
                    previousItems = previousItems+max_key 
                    break 
                    
                else:
                    indx = cmi_values.index(max_cmi)
                    max_key = keys[indx]

                final_dictcmi[max_key] = max_cmi

                #update the imputs of the cmi estimation
                keys.remove(max_key)
                previousItems.append(max_key)
                previousItems_val.append(ans[max_key])

            #insert the dict values in the reduced table
            no_dup_df.loc[len(no_dup_df)] = [*ans, list(final_dictcmi.values()), previousItems, 1]

    return no_dup_df

    
def Evaluate_DynamicModel(args):
    """
    Evaluate adaptive screening model on dataset.

    Parameters (packed in args tuple):
    data        : dataset
    earlyStop   : early stop zero threshold
    start_n     : min questions before negative stop
    start_p     : min questions before positive stop
    items       : question list
    true_label  : label column
    test_th     : final decision threshold
    max_value   : max answer value
    loss        : loss thresholds
    k           : KNN neighbors
    order_type  : 'random', 'standard', or 'cmi'
    itemOrder   : precomputed CMI ordering table

    Returns:
    performance metrics, 
    predictions list (0, 1), 
    questions administered stats list, 
    reduced dataframe with unique answers patterns, prediction and thresholds.
    """
    
    data, earlyStop, start_n, start_p, items, true_label, test_th, max_value, loss, k, order_type, itemOrder= args
    rand_items = items.copy()
    tp = fp = tn = fn = 0
    q_total = 0
    q_stat = []
    pred_vec = []

    if order_type != 'random':
        no_dup_df = pd.DataFrame(columns = items+ ['pred', 'q', 'lowerTH_list', 'upperTH_list', 'N'])
    else:
        no_dup_df = None

    count_progress=0

    for i in data.index:
        count_progress+=1
        print(f"Progress: {round((count_progress/len(data))*100, 2)}%", end="\r")
        ans = data.loc[i, items].values
        items_temp = items.copy()

        if order_type =='cmi' or order_type =='standard':
            # Use stored results if identical pattern exists
            if (ans == no_dup_df.loc[:, items]).all(axis=1).any():
                ind = no_dup_df.index[(ans == no_dup_df.loc[:, items]).all(axis=1)]
                no_dup_df.loc[ind, 'N'] += 1
                pred = no_dup_df.loc[ind, 'pred'].values[0]
                q = no_dup_df.loc[ind, 'q'].values[0]
            else:
                if order_type == 'cmi':
                    ind = itemOrder.index[(ans == itemOrder.loc[:, items]).all(axis=1)]
                    data = data[itemOrder.loc[ind[0], 'orderByValue']+[true_label]]
                    items_temp = itemOrder.loc[ind[0], 'orderByValue']
            
        else:
            # Random question order
            random.shuffle(rand_items)
            data = data[rand_items+[true_label]]
            items_temp = rand_items.copy()
            
        # Screen patient
        pred, q, lowerTH_list, upperTH_list= screenPatient(data, i, earlyStop, start_n, start_p, items_temp, true_label, test_th, max_value, loss, k)
        q_total += q
        q_stat.append(q)
        if order_type != 'random':
            no_dup_df.loc[len(no_dup_df)] = [*ans, pred, q, lowerTH_list, upperTH_list, 1]

        pred_vec.append(pred)
        ground_truth = data[true_label][i]
        
        # Update confusion matrix
        if (pred == 1) & (ground_truth == 1):
            tp += 1
        if (pred == 1) & (ground_truth == 0):
            fp += 1
        if (pred == 0) & (ground_truth == 1):
            fn += 1
        if (pred == 0) & (ground_truth == 0):
            tn += 1

    sensitivity = round(tp / (tp + fn), 2) 
    specificity = round(tn / (tn + fp), 2) 
    youden = round(sensitivity + specificity - 1, 2)
    avg = round(q_total / len(data), 2)

    return (youden, sensitivity, specificity, avg, tp, fp, tn, fn, pred_vec, q_stat, no_dup_df)

def static_shortModel(data, gtruth, items, th):
    short_test = data[items].sum(axis=1)
    for i in th:
        print('cut_off: ', i)
        tp = len(data.loc[(short_test>=i) & (data[gtruth]>=1)])
        fn = len(data.loc[(short_test<i) & (data[gtruth]>=1)])
        fp = len(data.loc[(short_test>=i) & (data[gtruth]<1)])
        tn = len(data.loc[(short_test<i) & (data[gtruth]<1)])
    
        print("Youden: %1.2f" % (tp/(tp+fn)+tn/(tn+fp)-1))
        print("Sensitivity: %1.2f" % (tp/(tp+fn)))
        print("Specificity: %1.2f" % (tn/(tn+fp)))
        print("Undetected: %d" %fn)
        print('tp', tp, 'fp', fp, 'tn', tn, 'fn', fn, '\n')


def split_data(data, target, hp_size):
    eva_df, hpoptimal_df = train_test_split(
    data,
    test_size=hp_size,
    random_state=42,
    stratify=data[target])
    return eva_df, hpoptimal_df


def print_output(output):
    """
    Pretty print for both:
    - Single run output (tuple)
    - Parallel output (list of tuples)
    """

    # If single result, wrap it into a list
    if isinstance(output, tuple):
        output = [output]

    print("\n")

    for i, result in enumerate(output, start=1):
        print(f"Run {i}")

        youden, sensitivity, specificity, avg, tp, fp, tn, fn, pred_vec, q_stat, duplicate_df = result
        print(f"Youden       : {youden:.2f}")
        print(f"Sensitivity  : {sensitivity:.2f}")
        print(f"Specificity  : {specificity:.2f}")
        print(f"Average      : {avg:.2f}")
        print(f"Undetected(fn): {fn}")
        print(f"tp: {tp}  fp: {fp}  tn: {tn}  fn: {fn}")
        print("-" * 30)

    return output


