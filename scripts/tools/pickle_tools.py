import pickle

def read_pickle(file_name):
    f = open(file_name, 'rb')
    temp = pickle.load(f)
    f.close()
    return temp

def write_pickle(data, file_name):
    dbfile2 = open(file_name, 'wb')
    pickle.dump(data, dbfile2)
    dbfile2.close()

if __name__ == '__main__':
    # 临时程序，分解global feature
    path = '/home/wangda/PROJECTS/Real_Time_Map_Merge/data/xijiao/'
    topology_point = [0, 8,16,34,41,55,73,96,115,129,140,154]
    gf = read_pickle(path + 'logg3d_descriptor.pickle')
    for i_, i in enumerate(topology_point):
        write_pickle(gf[i], path + str(i_) + '_b_gd.pickle')